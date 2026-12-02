"""Look at one image and say what objects are on the table.

Uses SmolVLM2 -- the vision-language model inside SmolVLA. SmolVLA itself
outputs robot actions, not words, so for "what is this?" we ask its VLM directly.

    python classify.py samples/table.jpg
"""
import json
import re
import sys

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

MODEL_ID = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"  # bigger/better: HuggingFaceTB/SmolVLM2-2.2B-Instruct

# Our categories, and words the model might use for each.
# Edit this to add your own household items.
CATEGORIES = {
    "bottle": ["bottle", "water bottle", "plastic bottle", "glass bottle", "flask"],
    "can": ["can", "soda can", "tin", "aluminum", "aluminium", "beverage can", "coke", "beer can"],
    "pcb": ["circuit board", "pcb", "printed circuit", "electronic board", "motherboard",
            "arduino", "raspberry pi", "green board", "chip", "microcontroller"],
    "cup": ["cup", "mug", "glass"],
    "tool": ["screwdriver", "pliers", "wrench", "scissors", "tape", "hammer"],
}

# Keep this generic: from straight above, the model often doesn't recognise the robot table as a "table"
GATE_PROMPT = "Is there an object in this image? Answer yes or no."
PROMPT = (
    "You are looking down at a table from a robot camera. "
    "Name the separate objects lying on the table as a short comma-separated list. "
    "Only name things you can clearly see. Do not list the table itself."
    # no example objects here: the small model copies them into its answer
)


class TableClassifier:
    def __init__(self, model_id=MODEL_ID):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        print(f"[classify] loading {model_id} on {self.device} ...")
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_id, dtype=self.dtype).to(self.device).eval()

    @torch.no_grad()
    def ask(self, image, question, max_new_tokens=200):
        """Ask any free-form question about an image. Returns the model's text answer."""
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
        prompt = self.processor.apply_chat_template(messages, add_generation_prompt=True)
        inputs = self.processor(text=prompt, images=[image], return_tensors="pt").to(self.device)
        inputs["pixel_values"] = inputs["pixel_values"].to(self.dtype)
        # repetition_penalty stops small models from looping ("1-2-3-4-5-...")
        out = self.model.generate(**inputs, do_sample=False, max_new_tokens=max_new_tokens,
                                  repetition_penalty=1.2)
        new_tokens = out[:, inputs["input_ids"].shape[1]:]  # drop the echoed prompt
        return self.processor.batch_decode(new_tokens, skip_special_tokens=True)[0].strip()

    def classify(self, image_path):
        image = Image.open(image_path).convert("RGB")  # IV3 may save BMP; RGB works for all
        # Small VLMs invent objects if the prompt assumes they exist, so check first
        gate = self.ask(image, GATE_PROMPT, max_new_tokens=3)
        if not gate.lower().startswith("yes"):
            return {"image": str(image_path), "objects": [], "raw_answer": f"(gate said: {gate})"}
        raw = self.ask(image, PROMPT, max_new_tokens=60)  # short cap: long answers are where it starts inventing
        objects = [{"text": name, "category": to_category(name)} for name in parse_names(raw)]
        return {"image": str(image_path), "objects": objects, "raw_answer": raw}


def parse_names(text):
    """Split the model's answer into object names (commas, ' - ' or new lines), drop bullets and repeats."""
    names = []
    for part in re.split(r",|\n| - |;", text):
        name = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*|^(?:a|an|the)\s+|[.\s]+$", "", part.strip().lower())
        if name and name not in names and len(name) < 40:
            names.append(name)
    return names


def to_category(text):
    """Map a free-text object description to one of our CATEGORIES (or 'other')."""
    name = text.lower().split(" - ")[0]  # match on the object name first ...
    for source in (name, text.lower()):  # ... then the whole description
        for cat, words in CATEGORIES.items():
            if any(re.search(rf"\b{re.escape(w)}s?\b", source) for w in words):
                return cat
    return "other"


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("images", nargs="+")
    p.add_argument("--model", default=MODEL_ID)
    args = p.parse_args()
    clf = TableClassifier(args.model)
    for path in args.images:
        print(json.dumps(clf.classify(path), indent=2))
