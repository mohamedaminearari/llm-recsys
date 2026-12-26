import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from llmrec.prompts.templates import to_chat


# one example -> tokens, and which of them the model is trained to predict
def encode_example(tokenizer, example):
    prompt = to_chat(tokenizer, example["prompt"])
    prompt_ids = tokenizer(prompt, add_special_tokens=False).input_ids
    answer_ids = tokenizer(example["completion"], add_special_tokens=False).input_ids
    answer_ids = answer_ids + [tokenizer.eos_token_id]  # learn where to stop

    input_ids = torch.tensor(prompt_ids + answer_ids)
    labels = torch.tensor([-100] * len(prompt_ids) + answer_ids)  # -100 = ignored
    return input_ids, labels


# pad the examples of a batch to the same length
def collate(batch):
    input_ids, labels = zip(*batch)
    mask = pad_sequence([torch.ones_like(ids) for ids in input_ids], batch_first=True)
    input_ids = pad_sequence(input_ids, batch_first=True)
    labels = pad_sequence(labels, batch_first=True, padding_value=-100)
    return input_ids, mask, labels


def finetune(model_name, examples, out_dir, load_in_4bit,
             epochs, batch_size, learning_rate, lora_r, lora_alpha, seed):
    torch.manual_seed(seed)

    # same 4-bit settings as in recommenders/llm.py
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    ) if load_in_4bit else None

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch.bfloat16,
        use_kernels=False,
        quantization_config=quantization,
        device_map="cuda",
    )
    # gets a 4-bit model ready for training, and saves memory
    if load_in_4bit:
        model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, LoraConfig(r=lora_r, lora_alpha=lora_alpha, task_type="CAUSAL_LM"))
    model.print_trainable_parameters()

    data = [encode_example(tokenizer, example) for example in examples]
    loader = DataLoader(data, batch_size=batch_size, shuffle=True, collate_fn=collate)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=learning_rate)

    model.train()
    for epoch in range(epochs):
        total = 0
        for input_ids, mask, labels in tqdm(loader):
            loss = model(
                input_ids=input_ids.to("cuda"),
                attention_mask=mask.to("cuda"),
                labels=labels.to("cuda"),
                use_cache=False,
            ).loss
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            total += loss.item()
        print("epoch", epoch + 1, "average loss", total / len(loader))

        # saves only the small LoRA add-on, after every epoch
        model.save_pretrained(out_dir)