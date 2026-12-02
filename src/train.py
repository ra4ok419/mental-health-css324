"""Fine-tuning and inference for transformer classifiers (notebooks 04, 04b)."""
import json

import numpy as np
import torch
from sklearn.metrics import f1_score
from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
                          EarlyStoppingCallback, Trainer, TrainingArguments, set_seed)

from src.common import ROOT, SEED

MODELS_DIR = ROOT / "models"


def encode(tok, texts, max_len=256, trunc="head"):
    """head: first max_len tokens. headtail: first and last max_len/2 tokens (end of long posts is often decisive)."""
    if trunc == "head":
        return tok(list(texts), truncation=True, max_length=max_len)["input_ids"]
    ids = tok(list(texts), truncation=False)["input_ids"]
    half = max_len // 2
    return [x if len(x) <= max_len else x[:half] + x[-half:] for x in ids]  # keeps [CLS] at start and [SEP] at end


class _DS(torch.utils.data.Dataset):
    def __init__(self, ids, y):
        self.ids, self.y = ids, list(y)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return {"input_ids": self.ids[i], "attention_mask": [1] * len(self.ids[i]), "labels": self.y[i]}


def train_classifier(name, base, train_df, val_df, labels, trunc="head", bf16=False, epochs=4, lr=2e-5, text_col="text_norm", seed=SEED):
    """Fine-tune `base` on train_df[text_col] -> train_df.y with class-weighted CE; early stopping on val macro-F1.
    Saves to models/<name>; skipped if it already exists."""
    out = MODELS_DIR / name
    if out.exists():
        print(f"{name}: уже обучена, пропускаю")
        return out
    set_seed(seed)
    tok = AutoTokenizer.from_pretrained(base)
    ds_tr = _DS(encode(tok, train_df[text_col], trunc=trunc), train_df.y)
    ds_va = _DS(encode(tok, val_df[text_col], trunc=trunc), val_df.y)
    counts = np.bincount(train_df.y, minlength=len(labels))
    class_w = torch.tensor(len(train_df) / (len(labels) * counts), dtype=torch.float)

    class WeightedTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            y = inputs.pop("labels")
            o = model(**inputs)
            loss = torch.nn.functional.cross_entropy(o.logits.float(), y, weight=class_w.to(o.logits.device))
            return (loss, o) if return_outputs else loss

    model = AutoModelForSequenceClassification.from_pretrained(  # fp32 weights: transformers 5 keeps the checkpoint dtype,
        base, num_labels=len(labels), id2label=dict(enumerate(labels)), label2id={l: i for i, l in enumerate(labels)},
        dtype=torch.float32)  # and deberta-v3 ships fp16 -> AdamW turns every weight into NaN on step 1
    assert all(p.dtype == torch.float32 for p in model.parameters())
    args = TrainingArguments(
        output_dir=str(ROOT / "checkpoints" / name), num_train_epochs=epochs, learning_rate=lr, warmup_steps=0.06, weight_decay=0.01,
        per_device_train_batch_size=8, gradient_accumulation_steps=2, per_device_eval_batch_size=32,
        fp16=not bf16, bf16=bf16, train_sampling_strategy="group_by_length", dataloader_num_workers=0,
        eval_strategy="epoch", save_strategy="epoch", save_total_limit=1,
        load_best_model_at_end=True, metric_for_best_model="macro_f1", greater_is_better=True,
        logging_steps=200, report_to="none", seed=seed,
    )
    trainer = WeightedTrainer(
        model=model, args=args, train_dataset=ds_tr, eval_dataset=ds_va, data_collator=DataCollatorWithPadding(tok),
        compute_metrics=lambda p: {"macro_f1": f1_score(p.label_ids, p.predictions.argmax(-1), average="macro")},
        callbacks=[EarlyStoppingCallback(early_stopping_patience=1)])
    trainer.train()
    trainer.save_model(str(out))
    tok.save_pretrained(str(out))
    json.dump({"base": base, "trunc": trunc, "log_history": trainer.state.log_history}, open(out / "train_info.json", "w"))
    return out


@torch.no_grad()
def predict_proba(path, texts, trunc="head", bs=32):
    """Softmax probabilities in the same order as `texts` (own loop: Trainer.predict reorders with group_by_length)."""
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path).cuda().eval()
    ids = encode(tok, texts, trunc=trunc)
    order = np.argsort([len(x) for x in ids])  # length-sorted batches: less padding
    out = np.zeros((len(ids), model.config.num_labels), dtype=np.float32)
    collate = DataCollatorWithPadding(tok)
    for i in range(0, len(ids), bs):
        idx = order[i:i + bs]
        b = collate([{"input_ids": ids[j], "attention_mask": [1] * len(ids[j])} for j in idx]).to("cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out[idx] = torch.softmax(model(**b).logits.float(), -1).cpu().numpy()
    return out
