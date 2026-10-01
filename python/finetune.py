"""Small CPU fine-tuning example. Adjust the constants below for your own run."""

import json
import os
from pathlib import Path
import random

import torch
from datasets import load_dataset
from huggingface_hub import snapshot_download
from safetensors.torch import load_file, save_file
from transformers import AutoTokenizer

from laya.common import QTYPES, build_model, build_sequence, collate_items


BASE_MODEL = "convaiinnovations/laya"
BASE_REVISION = "55cf4c4ebb4ebe31b2550e8bdf3bd21b99753851"
OUTPUT_DIR = Path(".models/laya-finetuned")
MAX_ITEMS = 32
EPOCHS = 1
LEARNING_RATE = 1e-4


def training_items(row, tokenizer, config):
    state = json.loads(row["state"])
    questions = json.loads(row["questions"])
    gold_answers = json.loads(row["gold"])

    for question_id, question in questions.items():
        gold = gold_answers.get(question_id)
        if gold is None:
            continue

        kind = question["type"]
        criteria = question.get("criteria", {})
        probabilities = gold.get("probabilities", {})
        if kind == "choice":
            labels = list(criteria)
            target = [float(probabilities.get(label, 0.0)) for label in labels]
        elif kind == "noul":
            target = [
                float(probabilities.get("false", 0.5)),
                float(probabilities.get("true", 0.5)),
            ]
        elif kind == "score":
            levels = len(criteria) if isinstance(criteria, list) else 4
            target = [float(probabilities.get(str(i), 0.0)) for i in range(levels)]
        else:
            continue

        total = sum(target)
        if total <= 0:
            continue
        target = [value / total for value in target]

        question_for_model = {
            "t": kind,
            "ins": question["instructions"],
            "crit": criteria,
        }
        sequence, markers = build_sequence(
            tokenizer,
            state,
            question_for_model,
            config.get("max_len", 512),
            config.get("head_max_len", 192),
        )
        if len(markers) != len(target):
            continue

        yield {
            "ids": sequence,
            "markers": markers,
            "qtype": QTYPES[kind],
            "target": target,
        }


def main():
    random.seed(42)
    torch.manual_seed(42)
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    device = torch.device("cpu")

    model_dir = Path(snapshot_download(BASE_MODEL, revision=BASE_REVISION))
    tokenizer = AutoTokenizer.from_pretrained(model_dir / "tokenizer")
    config_path = model_dir / "rl_agent_config.json"
    config = json.loads(config_path.read_text())

    items = []
    dataset = load_dataset("LocalLLaMA/typed-decisions", "all", split="train")
    for row in dataset:
        items.extend(training_items(row, tokenizer, config))
        if len(items) >= MAX_ITEMS:
            break
    items = items[:MAX_ITEMS]
    if not items:
        raise RuntimeError("No labeled training items found in the dataset")
    random.shuffle(items)

    model = build_model(config, encoder_dir=str(model_dir / "encoder"), pretrained=False)
    model.load_state_dict(load_file(str(model_dir / "model.safetensors")), strict=True)
    # Keep the large encoder fixed for a lightweight CPU example; train the decision heads.
    for parameter in model.encoder.parameters():
        parameter.requires_grad = False
    model.to(device).train()
    model.encoder.eval()
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=LEARNING_RATE,
    )

    for epoch in range(EPOCHS):
        random.shuffle(items)
        total_loss = 0.0
        for item in items:
            batch = collate_items([[item]], tokenizer.pad_token_id)
            logits, _ = model(
                batch["input_ids"].to(device),
                batch["attention_mask"].to(device),
                batch["marker_pos"].to(device),
                batch["marker_mask"].to(device),
                batch["qtype"].to(device),
            )
            mask = batch["marker_mask"].to(device)
            target = batch["target"].to(device)
            loss = -(target * torch.log_softmax(logits.masked_fill(~mask, -1e4), -1)).sum(-1).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"epoch {epoch + 1}/{EPOCHS}: loss={total_loss / len(items):.4f}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    weights = {
        name: tensor.detach().half().contiguous().cpu()
        for name, tensor in model.state_dict().items()
    }
    save_file(weights, str(OUTPUT_DIR / "model.safetensors"))
    model.encoder.config.save_pretrained(OUTPUT_DIR / "encoder")
    tokenizer.save_pretrained(OUTPUT_DIR / "tokenizer")
    config["temperature"] = [1.0, 1.0, 1.0]
    config.pop("temperature_by_options", None)
    config["fine_tuned"] = True
    (OUTPUT_DIR / "rl_agent_config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(f"Saved {len(items)} training items to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
