import torch
from peft import PeftModel
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from llmrec.prompts.templates import build_prompt, to_chat
from llmrec.recommenders.base import Recommender


class LLMRecommender(Recommender):
    def __init__(self, model_name, titles, alpha, load_in_4bit=False, make_prompt=build_prompt):
        self.titles = titles  # item_id -> title
        self.alpha = alpha    # 0 = no length correction, 1 = average per token
        self.make_prompt = make_prompt

        # 4-bit stores the weights in much less memory, for bigger models
        quantization = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        ) if load_in_4bit else None

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            dtype=torch.bfloat16,
            use_kernels=False,
            quantization_config=quantization,
            device_map="cuda",  # load straight onto the GPU
        ).eval()

    # text -> list of token numbers
    def encode(self, text):
        return self.tokenizer(text, add_special_tokens=False).input_ids

    # score = how likely the model is to answer with each title
    def score(self, history, candidates):
        prompt = self.make_prompt([self.titles[item] for item in history])
        prompt_ids = self.encode(to_chat(self.tokenizer, prompt))
        title_ids = [self.encode(self.titles[item]) for item in candidates]

        # one row per candidate: prompt + title, padded to the same length
        rows = [torch.tensor(prompt_ids + ids) for ids in title_ids]
        batch = pad_sequence(rows, batch_first=True).to("cuda")
        mask = pad_sequence([torch.ones_like(r) for r in rows], batch_first=True).to("cuda")

        with torch.no_grad():
            logits = self.model(input_ids=batch, attention_mask=mask).logits

        # keep only the positions that predict the title tokens
        start = len(prompt_ids) - 1
        log_probs = logits[:, start:].float().log_softmax(dim=-1)

        scores = []
        for row, ids in enumerate(title_ids):
            positions = list(range(len(ids)))
            total = log_probs[row, positions, ids].sum().item()
            scores.append(total / len(ids) ** self.alpha)
        return scores


# the same recommender, with the trained LoRA add-on on top
class FinetunedRecommender(LLMRecommender):
    def __init__(self, model_name, titles, alpha, adapter_dir, load_in_4bit=False):
        super().__init__(model_name, titles, alpha, load_in_4bit)
        self.model = PeftModel.from_pretrained(self.model, adapter_dir).eval()