from __future__ import annotations

from transformers import SegformerForSemanticSegmentation


def build_id2label(class_names: list[str]) -> tuple[dict[int, str], dict[str, int]]:
    id2label = {index: name for index, name in enumerate(class_names)}
    label2id = {name: index for index, name in id2label.items()}
    return id2label, label2id


def create_model(pretrained_model_name: str, class_names: list[str]) -> SegformerForSemanticSegmentation:
    id2label, label2id = build_id2label(class_names)
    return SegformerForSemanticSegmentation.from_pretrained(
        pretrained_model_name,
        num_labels=len(class_names),
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True,
    )
