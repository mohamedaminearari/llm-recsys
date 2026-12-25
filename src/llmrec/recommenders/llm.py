import torch
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoModelForCausalLM, AutoTokenizer

from peft import PeftModel

from llmrec.prompts.templates import build_prompt, to_chat
from llmrec.recommenders.base import Recommender


class LLMRecommender(Recommender):
    def __init__(self, model_name, titles, alpha, make_prompt=build_prompt):
        self.make_prompt = make_prompt
        self.titles = titles  # item_id -> title
        self.alpha = alpha    # 0 = no length correction, 1 = average per token
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16, use_kernels=False)
        self.model.to("cuda").eval()

    # text -> list of token numbers
    def encode(self, text):
        return self.tokenizer(text, add_special_tokens=False).input_ids

    # score = how likely the model is to answer with each title
    def score(self, history, candidates):
        prompt = self.make_prompt([self.titles[item] for item in history])
        chat = to_chat(self.tokenizer, prompt)
        prompt_ids = self.encode(chat)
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
    def __init__(self, model_name, titles, alpha, adapter_dir):
        super().__init__(model_name, titles, alpha)
        self.model = PeftModel.from_pretrained(self.model, adapter_dir).eval()