TASK_DETAILS = {
    "antenna_size": """
Target: antenna size.
Location and shape: the antenna are the outer pair of appendages attached farther apart on the upper-left and upper-right sides of the head. Each antenna bends gently outwards. 
Do not confuse antennae with the legs, which attach to the thorax. Do not confuse antennae with the mandibles, which are inner pair of appendages attached close together near the front or top-center of the head.
Ignore all other body parts, color, bristles, and line thickness.
""",
    "antenna_size_reference": """
Target: antenna size.
The antennae are the outer pair of thin, segmented appendages attached farther apart on the upper-left and upper-right sides of the head. Compare their full visible length from the head to the tips.
Do not confuse antennae with the six legs attached to the thorax or with the inner, curved mandibles attached close together near the front of the head.
Ignore all other body parts, color, bristles, and line thickness.
""",
    "antenna_size_object": """
Target: the outer pair of thin, segmented appendages attached far apart near the upper-left and upper-right sides of each object's head-like front section. Each target appendage bends gently outward.
Do not confuse them with the six appendages attached to the middle section or with the inner, curved pincer-like pair attached close together near the front center.
Compare the full visible length of the target appendages. Ignore all other parts, color, fine hairs, and line thickness.
""",
    "hair_density": """
Target: bristle density.
Location and shape: bristles are the numerous fine, short, hair-like strokes projecting from the outer
edges and surfaces of the head, thorax, abdomen, legs, and antennae. Compare their visible number and
spacing over the whole ant. Denser means more bristles packed more closely together. Do not count thick
body outlines or joint boundaries as bristles. Ignore body-part sizes, bristle length, and color.
""",
    "leg_size": """
Target: leg size.
Location and shape: the legs are the six long, segmented appendages attached to the thorax in the middle
of the body, with three legs extending from each side. Compare their full visible extent from the thorax
to their tips. Do not confuse the forward-pointing antennae or mandibles with legs. Ignore other body
parts, color, bristles, and line thickness.
""",
    "mandible_size": """
Target: mandible size.
Location and shape: the mandibles are inner pair of appendages attached close together near the front or top-center of the head. 
They appear curved and pincer-like. Do not confuse mandibles with antennae, which are the outer pair of appendages attached farther apart on the upper-left and upper-right sides of the head. 
Ignore other body parts, color, bristles, and line thickness.
""",
    "mandible_mutation": """
Target: mandible size.
Location and shape: the mandibles are a paired set of short, narrow appendages projecting horizontally from opposite sides near the front of the thorax, just below the head. Each is mostly straight, rectangular, and tapers slightly toward a squared tip.
Ignore other body parts, color, bristles, and line thickness.
""",

    "mandible_size_reference": """
Target: mandible size.
The mandibles are the inner pair of curved appendages attached close together near the front or top-center of the head. Compare their full visible length and size from the head to their tips.
Do not confuse mandibles with antennae, which are the outer pair of thin, segmented appendages attached farther apart on the upper-left and upper-right sides of the head.
Ignore all other body parts, color, bristles, and line thickness.
""",
    "mandible_size_object": """
Target: the inner pair of curved, pincer-like appendages attached close together near the front or top-center of each object's head-like front section.
Do not confuse them with the outer pair of thin, segmented appendages attached farther apart on the upper-left and upper-right sides.
Compare the full visible length of the target appendages. Ignore all other parts, color, fine hairs, and line thickness.
""",
}


CLASSIFICATION_COLOR_PARTS_NO_REFERENCE_INSTRUCTION = """
You are analyzing a synthetic image of an ant body with one anatomical structure highlighted in green.

Task:
Identify the anatomical structure highlighted in green and select the matching answer choice.

Rules:
- Focus only on the green-highlighted structure.
- Treat the highlight color only as a marker of the target; do not use color as anatomical evidence.
- Identify the highlighted structure from its shape and location on the ant.
- The possible structures are abdomen, waist, thorax, head, legs, mandibles, antennae, eyes, and bristles.
- Select exactly one of the provided answer choices.
- Return only the letter of the selected choice. Do not provide reasoning.
""".strip()


CLASSIFICATION_COLOR_PARTS_REFERENCE_INSTRUCTION = """
You are an expert in ant anatomy.

Image setup:
You are provided with two images in this order:
1. A labeled reference diagram of an ant body.
2. A query image with one anatomical structure highlighted in green.


Task:
Identify the highlighted structure in the query image by matching its shape and spatial location to
the labeled structures in the reference diagram, then select the matching answer choice.

Rules:
- Treat the first image only as the reference and the second image as the query.
- Treat green only as a marker of the query target; do not identify anatomy by color.
- Ignore color and drawing-style differences between the two images.
- Match anatomical shape and spatial location.
- Select exactly one of the provided answer choices.
- Return only the letter of the selected choice. Do not provide reasoning.
""".strip()


HIGHLIGHT_CLASSIFICATION_TASKS = {
    "classification_color_antenna",
    "classification_color_mandible",
}


SEGMENTED_ANTENNA_SIZE_INSTRUCTION = """
You are analyzing synthetic ant body anatomy. The left half contains the left ant, and the right half contains the right ant. In each ant, only the antennae are segmented in green.

Antennae:
The green segmented regions in the image are the antennae.
Treat only the green regions as antennae.
The left half contains the left ant and the right half contains the right ant. Each ant body has its own green antenna region(s).
Do NOT consider any other structures as antennae.

Task:
Compare the visible antenna area of the left ant body with that of the right ant body.
Decide which ant body has the longer antennae.

Rules:
- Use the green region only to locate the antennae; green does not itself indicate the length category.
- Judge the full visible antenna length from the attachment points on the head to the tips.
- Ignore the head, mandibles, legs, all other body parts, bristles, color differences, and line thickness.
- Compare the two ants with each other; do not assign an absolute short, medium, or long category.
- Use only the single side-by-side query image. There is no reference image.
- Select exactly one of the provided answer choices.
- Return only the letter of the selected choice. Do not provide reasoning.
""".strip()


SEGMENTED_MANDIBLE_SIZE_INSTRUCTION = """
You are analyzing synthetic ant body anatomy. The left half contains the left ant, and the right half contains the right ant. In each ant, only the mandibles are segmented in green.

Mandibles:
The green segmented regions in the image are the mandibles.
Treat only the green regions as mandibles.
The left half contains the left ant and the right half contains the right ant. Each ant body has its own green mandible region(s).
Do NOT consider any other structures as mandibles.

Task:
Compare the visible mandible area of the left ant body with that of the right ant body.
Decide which ant body has the longer mandibles.

Rules:
- Use the green region only to locate the mandibles; green does not itself indicate the length category.
- Judge the full visible length of both mandibles from their attachment points on the head to their tips.
- The mandibles are the inner pair of curved, pincer-like appendages attached close together near the front or top-center of the head.
- Do not confuse them with the antennae, which are attached farther apart on the upper-left and upper-right sides of the head.
- Ignore the head, antennae, legs, all other body parts, bristles, color differences, and line thickness.
- Compare the two ants with each other; do not assign an absolute small, medium, or large category.
- Use only the single side-by-side query image. There is no reference image.
- Select exactly one of the provided answer choices.
- Return only the letter of the selected choice. Do not provide reasoning.
""".strip()


SEGMENTED_SIZE_OBJECT_INSTRUCTION = """
Task:
Compare the green regions on the left and right sides. Select the side with longer green regions, or select the same-length choice if they are approximately equal.

Rules:
- Focus only on the green regions.
- Compare their full visible lengths.
- Ignore everything that is not green.
- Select exactly one of the provided answer choices.
- Return only the letter of the selected choice. Do not provide reasoning.
""".strip()


COMPARISON_REFERENCE_SETUP = {
    "antenna_size": """Image setup:
You are provided with two images in this order:
1. A reference ant image in which the structures highlighted in green are the antennae. Use their location and shape only to recognize antennae.
2. A query image containing two ant bodies side by side. Compare antenna size only between these two query ants.

Do not compare the reference ant with either query ant and do not use the reference's antenna size as an answer.
""",
    "antenna_size_reference": """Image setup:
You are provided with two images in this order:
1. A reference image containing two ants with their antennae highlighted in green. In this reference image, the left ant has longer antennae than the right ant. Use the green highlights only to learn the antennae's shape and location, and use the left-longer example to understand the intended length comparison.
2. A query image containing two ant bodies side by side. Compare antenna size only between the two query ants.

Do not compare a reference ant with a query ant. Do not copy the reference answer automatically: determine whether the left or right query ant has longer antennae, or whether they are approximately the same length.
""",
    "antenna_size_object": """Image setup:
You are provided with two images in this order:
1. A reference image in which the target appendages are highlighted in green. Use the example only to learn their shape and location.
2. A query image containing two objects side by side. Compare the target appendages only between these two query objects.

Do not compare the reference object with either query object and do not use the reference object's appendage length as an answer.
""",
    "mandible_size": """Image setup:
You are provided with two images in this order:
1. An anatomical reference diagram showing where the mandibles are located. Use it only to locate and recognize mandibles.
2. A query image containing two ant bodies side by side. Compare mandible size only between these two query ants.

Do not compare the reference ant with either query ant and do not use the reference's mandible size as an answer.
""",
    "mandible_mutation": """Image setup:
You are provided with two images in this order:
1. An anatomical reference diagram showing the mutated mandibles. Use it only to locate and recognize the mandibles.
2. A query image containing two ant bodies side by side. Compare mandible size only between these two query ants.

Do not compare the reference ant with either query ant and do not use the reference's mandible size as an answer.
""",
    "mandible_size_reference": """Image setup:
You are provided with two images in this order:
1. A reference image containing two ants with their mandibles highlighted in green. In this reference image, the left ant has longer mandibles than the right ant. Use the green highlights only to learn the mandibles' shape and location, and use the left-longer example to understand the intended length comparison.
2. A query image containing two ant bodies side by side. Compare mandible size only between the two query ants.

Do not compare a reference ant with a query ant. Do not copy the reference answer automatically: determine whether the left or right query ant has longer mandibles, or whether they are approximately the same length.
""",
    "mandible_size_object": """Image setup:
You are provided with two images in this order:
1. A reference image in which the target appendages are highlighted in green. Use the example only to learn their shape and location.
2. A query image containing two objects side by side. Compare the target appendages only between these two query objects.

Do not compare the reference object with either query object and do not use the reference object's appendage length as an answer.
""",
}


def instruction_selection(task, use_example=False):
    """Return the instruction for one synthetic ant task."""
    if task in {"antenna_size_segmented_object", "mandible_size_segmented_object"}:
        return SEGMENTED_SIZE_OBJECT_INSTRUCTION
    if task == "antenna_size_segmented":
        return SEGMENTED_ANTENNA_SIZE_INSTRUCTION
    if task == "mandible_size_segmented":
        return SEGMENTED_MANDIBLE_SIZE_INSTRUCTION
    if task == "classification_color_parts" or task in HIGHLIGHT_CLASSIFICATION_TASKS:
        return (
            CLASSIFICATION_COLOR_PARTS_REFERENCE_INSTRUCTION
            if use_example else CLASSIFICATION_COLOR_PARTS_NO_REFERENCE_INSTRUCTION
        )
    if task not in TASK_DETAILS:
        raise ValueError(f"Unknown ant task: {task}")
    if task in {"antenna_size_object", "mandible_size_object"}:
        image_setup = (
            COMPARISON_REFERENCE_SETUP[task]
            if use_example else
            """Image setup:
You are provided with one query image containing two objects side by side.
"""
        )
        return f"""
You are analyzing two synthetic objects.

{image_setup.strip()}

The left half contains the left object, and the right half contains the right object.

Task:
Compare only the requested target feature and select the matching answer choice.

{TASK_DETAILS[task].strip()}

Comparison rules:
- Choose the left option when the target appendages are longer on the left object.
- Choose the same option when their lengths are approximately equal on both objects.
- Choose the right option when the target appendages are longer on the right object.
- Ignore all color differences; color does not indicate the answer in the query image.
- Use only visible evidence from the query image.
- Return only the letter of the selected choice. Do not provide reasoning.
""".strip()
    if use_example:
        image_setup = COMPARISON_REFERENCE_SETUP.get(task, """Image setup:
You are provided with two images in this order:
1. A labeled reference diagram of one ant body. Use it only to locate and recognize anatomical parts.
2. A query image containing two ant bodies side by side. Compare only these two query ants.

Do not compare the reference ant with either query ant and do not use the reference's body-part as an answer.
""")
    else:
        image_setup = """Image setup:
You are provided with one query image containing two ant bodies side by side.
"""
    return f"""
You are analyzing synthetic ant body anatomy.

{image_setup.strip()}

The left half contains the left ant, and the right half contains the right ant.

Task:
Compare only the requested target body-part and select the matching answer choice.

{TASK_DETAILS[task].strip()}

Comparison rules:
- Choose the left option when the target is {"denser" if task == "hair_density" else "longer"} on the left ant.
- Choose the same option when the target {"density" if task == "hair_density" else "length"} is approximately equal on both ants.
- Choose the right option when the target is {"denser" if task == "hair_density" else "longer"} on the right ant.
- Ignore all color differences; color does not indicate the answer.
- Use only visible evidence from the image.
- Return only the letter of the selected choice. Do not provide reasoning.
""".strip()
