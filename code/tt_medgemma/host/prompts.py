"""Chat messages for each task. Rendering goes through the pinned upstream chat template only.

System prompts are the model-card role instructions as used in Google-Health/medgemma
notebooks/quick_start_with_hugging_face.ipynb (commit a60a66024f6153496dfa9490dba12d4f1fbd092e).
The MedQA user template is verbatim from notebooks/evaluate_on_medqa.ipynb (Apache-2.0).
That template: Copyright 2026 Google LLC, licensed under the Apache License, Version 2.0.
"""

IMAGE_SYSTEM = "You are an expert radiologist."
TEXT_SYSTEM = "You are a helpful medical assistant."

MEDQA_TEMPLATE = """Answer the given question. Think step by step.
You can directly provide the answer (A single letter), without further additions. E.g. "Final Answer: (A)".
Question: {question}
{options}
"""

VQA_SUFFIX = "Answer with a single word or short phrase."
"""Port choice, not upstream: the MedGemma VQA-RAD eval prompt is not published. Kept fixed so CPU and TT runs compare."""


def _sys(text: str) -> dict:
    return {"role": "system", "content": [{"type": "text", "text": text}]}


def vqa_messages(image, question: str) -> list[dict]:
    return [
        _sys(IMAGE_SYSTEM),
        {"role": "user", "content": [{"type": "text", "text": f"{question}\n{VQA_SUFFIX}"}, {"type": "image", "image": image}]},
    ]


def medqa_user_text(question: str, options: dict[str, str]) -> str:
    opts = " ".join(f"({k}) {options[k]}" for k in "ABCD")
    return MEDQA_TEMPLATE.format(question=question, options=opts)


def medqa_messages(question: str, options: dict[str, str]) -> list[dict]:
    return [_sys(TEXT_SYSTEM), {"role": "user", "content": [{"type": "text", "text": medqa_user_text(question, options)}]}]


def describe_messages(image, prompt: str = "Describe this X-ray") -> list[dict]:
    return [_sys(IMAGE_SYSTEM), {"role": "user", "content": [{"type": "text", "text": prompt}, {"type": "image", "image": image}]}]
