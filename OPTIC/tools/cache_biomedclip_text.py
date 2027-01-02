"""Cache BioMedCLIP text prompt embeddings (P0--P3) for GeoLISA OD/OC."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from open_clip import create_model_from_pretrained, get_tokenizer

MODEL_ID = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
TARGET = "optic nerve head"
MODALITY = "fundus image"
PROMPT_TEMPLATE = (
    "Give a sentence caption that describes the unique visual features of "
    "[TARGET] in [MODALITY]."
)

# Descriptive clinical captions instantiated from the Section III-B template
# for [TARGET]="optic nerve head" in [MODALITY]="fundus image" (Section V,
# Table X).  Caption 1 matches Figure 2 of the manuscript verbatim.
DESCRIPTIVE_PROMPTS: tuple[str, ...] = (
    "The optic nerve head appears as a round to oval disc with a central physiologic cup, from whose surface radiating retinal vessels emerge.",
    "In a fundus image, the optic nerve head forms a well-demarcated bright yellowish-pink optic disc surrounding a paler depressed central optic cup.",
    "The optic nerve head exhibits a peripheral neuroretinal rim bounded by a sharp circular disc margin and an inner cup depression traversed by central retinal vessels.",
    "Within a color fundus image, the optic nerve head stands out against the darker surrounding retina as a luminous oval disc containing a lighter central cup excavation.",
    "The optic nerve head presents a concentric disc-and-cup structure where retinal arteries and veins branch radially across the neuroretinal rim into the retina.",
    "A clinical fundus image shows the optic nerve head as a bright nasal landmark with a distinct outer scleral ring and a pale central physiologic cup.",
    "The optic nerve head displays a smooth circular outer disc contour enclosing an annular orange-pink neuroretinal rim and a recessed central optic cup.",
    "In retinal fundus photography, the optic nerve head is characterized by focal pallor in the central cup contrasted against the vascularized surrounding optic disc.",
    "The optic nerve head forms a localized oval elevation with a depressed pale central cup and major retinal vessel trunks emerging from its nasal aspect.",
    "Across fundus images, the optic nerve head preserves a nested anatomical geometry consisting of an outer optic disc boundary and an inner physiologic cup.",
)

PROMPT_DESIGNS: dict[str, list[str]] = {
    "P0": [TARGET],
    "P1": list(DESCRIPTIVE_PROMPTS[:1]),
    "P2": list(DESCRIPTIVE_PROMPTS[:5]),
    "P3": list(DESCRIPTIVE_PROMPTS[:10]),
}
PROMPTS: list[str] = PROMPT_DESIGNS["P2"]


def resolve_prompts(prompt_design: str, prompts_file: str | None) -> list[str]:
    if prompts_file:
        path = Path(prompts_file)
        if path.suffix.lower() == ".json":
            loaded = json.loads(path.read_text())
            if (
                not isinstance(loaded, list)
                or len(loaded) == 0
                or not all(isinstance(item, str) and item.strip() for item in loaded)
            ):
                raise ValueError("--prompts-file JSON must be a non-empty list of strings")
            return [item.strip() for item in loaded]
        lines = [line.strip() for line in path.read_text().splitlines() if line.strip()]
        if not lines:
            raise ValueError("--prompts-file contains no non-empty prompt lines")
        return lines
    return list(PROMPT_DESIGNS[prompt_design])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--prompt-design",
        choices=sorted(PROMPT_DESIGNS),
        default="P2",
        help="Prompt configuration from Section V (P0=1 class name, P1=1, P2=5, P3=10).",
    )
    parser.add_argument(
        "--prompts-file",
        help="Optional newline-delimited or JSON list file overriding --prompt-design.",
    )
    args = parser.parse_args()
    prompts = resolve_prompts(args.prompt_design, args.prompts_file)
    device = torch.device(args.device)
    model, _ = create_model_from_pretrained(MODEL_ID)
    tokenizer = get_tokenizer(MODEL_ID)
    model = model.to(device).eval()
    tokens = tokenizer(prompts, context_length=256).to(device)
    with torch.no_grad():
        embeddings = F.normalize(model.encode_text(tokens), dim=-1).cpu()
    expected_shape = (len(prompts), 512)
    if embeddings.shape != expected_shape:
        raise RuntimeError(
            f"unexpected BioMedCLIP text shape: {tuple(embeddings.shape)} != {expected_shape}"
        )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    design_label = "custom" if args.prompts_file else args.prompt_design
    torch.save(
        {
            "model": MODEL_ID,
            "prompt_design": design_label,
            "target": TARGET,
            "modality": MODALITY,
            "template": PROMPT_TEMPLATE,
            "prompts": prompts,
            "text_embeddings": embeddings,
        },
        output,
    )
    print(
        f"saved {tuple(embeddings.shape)} ({design_label}) embeddings to {output}"
    )


if __name__ == "__main__":
    main()
