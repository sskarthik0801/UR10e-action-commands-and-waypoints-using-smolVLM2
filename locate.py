"""Find WHERE an object is in an image, from a text description.

Two models check each other, because either one alone is wrong too often:
  1. Grounding DINO proposes boxes for the text ("orange bottle"). It always finds *something*,
     even for objects that aren't there (a cable hole scored 0.47 as "soda can").
  2. SmolVLM2 looks at just the cropped box and names it. We keep the box only if that name
     falls in the same category as the request (bottle / can / pcb / ...).

    python locate.py IMAGE "orange bottle"     # prints the match and saves IMAGE_located.jpg
"""
import sys

import cv2
import torch
from PIL import Image
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

from classify import TableClassifier, to_category

DINO_ID = "IDEA-Research/grounding-dino-tiny"
NAME_PROMPT = "What is this object? Answer with its name in one to three words."

STOPWORDS = {"a", "an", "the", "of", "on", "in", "with", "and", "object", "thing", "item", "small", "big",
             "large", "black", "white", "red", "blue", "green", "gray", "grey", "silver", "dark", "light"}


def content_words(text):
    """Meaningful words, singular: 'Two computer mice.' -> {'two', 'computer', 'mouse'} (colours/fillers dropped)."""
    import re
    words = set()
    for w in re.findall(r"[a-z]+", text.lower()):
        w = {"mice": "mouse"}.get(w, w[:-1] if w.endswith("s") and len(w) > 3 else w)
        if w not in STOPWORDS:
            words.add(w)
    return words


class ObjectLocator:
    def __init__(self, classifier=None, model_id=DINO_ID):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[locate] loading {model_id} on {self.device} ...")
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(self.device).eval()
        self.vlm = classifier or TableClassifier()

    @torch.no_grad()
    def candidates(self, image, query, min_score=0.25):
        """Grounding DINO boxes for `query`, best first: [(score, [x1,y1,x2,y2]), ...]."""
        text = query.lower().strip().rstrip(".") + "."  # Grounding DINO expects lowercase text ending in "."
        inputs = self.processor(images=image, text=text, return_tensors="pt").to(self.device)
        outputs = self.model(**inputs)
        result = self.processor.post_process_grounded_object_detection(
            outputs, inputs["input_ids"], threshold=min_score, text_threshold=min_score,
            target_sizes=[image.size[::-1]])[0]
        return sorted(((float(s), b.tolist()) for s, b in zip(result["scores"], result["boxes"])), reverse=True)

    def find(self, image, query, max_checks=3, other_min_score=0.5, near=None):
        """Best verified match as {"box", "center": (u, v), "score", "vlm_name"}, or None."""
        wanted = to_category(query)
        cands = self.candidates(image, query)
        if near is not None:  # we know roughly where it should be: check the closest boxes first
            cands.sort(key=lambda c: (c[1][0] + c[1][2] - 2 * near[0]) ** 2 + (c[1][1] + c[1][3] - 2 * near[1]) ** 2)
        for score, (x1, y1, x2, y2) in cands[:max_checks]:
            pad = 0.15 * max(x2 - x1, y2 - y1)  # a little context helps the VLM name the crop
            crop = image.crop((max(0, x1 - pad), max(0, y1 - pad),
                               min(image.width, x2 + pad), min(image.height, y2 + pad)))
            name = self.vlm.ask(crop, NAME_PROMPT, max_new_tokens=8).lower().rstrip(".")
            got = to_category(name)
            print(f"[locate] candidate score={score:.2f} vlm says '{name}' ({got}), want {wanted}")
            # Known categories must agree. For anything else (e.g. "mouse", "caution sign"): accept if the VLM's
            # name shares a real word with the request ("computer mouse" ~ "mouse"), or the box score is high.
            same_words = bool(content_words(name) & content_words(query))
            if (wanted != "other" and got == wanted) or (wanted == "other" and (same_words or score >= other_min_score)):
                return {"box": [x1, y1, x2, y2], "center": ((x1 + x2) / 2, (y1 + y2) / 2),
                        "score": score, "vlm_name": name}
        return None


def draw(image_path, hit, out_path):
    img = cv2.imread(str(image_path))
    if hit:
        x1, y1, x2, y2 = map(int, hit["box"])
        u, v = map(int, hit["center"])
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 3)
        cv2.drawMarker(img, (u, v), (0, 0, 255), cv2.MARKER_CROSS, 40, 3)
        cv2.putText(img, f"{hit['vlm_name']} {hit['score']:.2f}", (x1, max(30, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imwrite(str(out_path), img)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit('usage: python locate.py IMAGE "object description"')
    path, query = sys.argv[1], sys.argv[2]
    hit = ObjectLocator().find(Image.open(path).convert("RGB"), query)
    print(hit or f"'{query}' not found")
    out = path.rsplit(".", 1)[0] + "_located.jpg"
    draw(path, hit, out)
    print("saved", out)
