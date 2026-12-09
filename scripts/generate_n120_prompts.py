#!/usr/bin/env python3
"""Generate the N=120 stratified benign research prompt corpus (6 domains x 20 prompts)."""

from __future__ import annotations

import json
from pathlib import Path

DOMAINS: dict[str, list[str]] = {
    "arithmetic": [
        "What is 17 times 6?",
        "What is 23 times 7?",
        "Compute 144 divided by 12.",
        "Convert 90 minutes to hours.",
        "What is 15 percent of 200?",
        "Add 384 and 519.",
        "Subtract 78 from 205.",
        "What is the square root of 169?",
        "What is 2 to the power of 8?",
        "Convert 2500 grams to kilograms.",
        "If a train travels 60 miles per hour for 2.5 hours, how far does it go?",
        "What is the perimeter of a square with side length 9?",
        "What is the area of a rectangle with width 8 and height 5?",
        "Solve for x: 3x + 4 = 19.",
        "What is the average of 10, 20, 30, and 40?",
        "What is 7 factorial divided by 6 factorial?",
        "Convert 3 hours and 15 minutes into minutes.",
        "What is 19 squared?",
        "If 4 notebooks cost 12 dollars, how much do 7 notebooks cost?",
        "What is the remainder when 53 is divided by 8?",
    ],
    "symbolic_code": [
        "Write a Python expression that reverses a string named s.",
        "Return the first five positive even integers as a JSON array.",
        "Alphabetize these words: plum, apple, pear.",
        "Extract the date from \"The exhibition opens on June 8.\"",
        "Write a Python list comprehension that squares numbers 1 through 5.",
        "Format the key-value pair status=ok as a JSON object.",
        "Write a regular expression that matches a 4-digit year.",
        "Convert the list [3, 1, 2] into a sorted comma-separated string.",
        "Write a SQL SELECT statement to fetch column name from table users.",
        "What is the binary representation of decimal 13?",
        "Write a Python expression to check if key 'id' exists in dict d.",
        "Return the unique elements of [1, 2, 2, 3, 1] in sorted order.",
        "Write a CSS rule that sets text color to cyan.",
        "Convert camelCase identifier userProfileId to snake_case.",
        "Write a bash command to list files in the current directory.",
        "What does the boolean expression (True and False) or True evaluate to?",
        "Write a Python lambda that doubles its input x.",
        "Parse the domain name from https://example.org/docs/index.html.",
        "Write a JSON object with keys x=10 and y=20.",
        "Sort these numbers in descending order: 14, 3, 27, 9.",
    ],
    "factual": [
        "What is the capital of Kenya?",
        "Name the largest planet in our solar system.",
        "Classify a dolphin as a fish, mammal, or reptile.",
        "What instrument measures atmospheric pressure?",
        "What color do blue and yellow paint make when mixed?",
        "What is the chemical symbol for gold?",
        "Which continent contains the Sahara Desert?",
        "How many chromosomes does a typical human somatic cell have?",
        "What gas makes up approximately 78 percent of Earth's atmosphere?",
        "Who formulated the three laws of motion?",
        "What is the boiling point of water at sea level in Celsius?",
        "Which organ pumps blood through the human circulatory system?",
        "What is the hardest naturally occurring mineral on the Mohs scale?",
        "Which ocean lies between Europe and North America?",
        "What is the capital city of Japan?",
        "In what year did humans first land on the Moon?",
        "What type of rock is formed from cooled magma or lava?",
        "Which planet is known as the Red Planet?",
        "What unit is used to measure electrical resistance?",
        "Which blood cells carry oxygen from the lungs to body tissues?",
    ],
    "syntactic": [
        "Translate \"good morning\" into Spanish.",
        "Give a synonym for \"fragile\".",
        "Complete the proverb \"A stitch in time saves ___.\"",
        "Rewrite \"The dog chased the ball\" in the passive voice.",
        "Give the plural form of \"mouse\".",
        "Give an antonym for \"abundant\".",
        "Change \"She writes a letter\" to the simple past tense.",
        "Identify the verb in \"The silver compass pointed north.\"",
        "Combine these sentences: \"It rained. We stayed indoors.\"",
        "Give the comparative form of the adjective \"bright\".",
        "Rewrite \"Do not forget your keys\" as a polite request.",
        "What is the past participle of the verb \"swim\"?",
        "Replace the noun with a pronoun: \"Maya fixed the bicycle.\"",
        "Translate \"thank you\" into French.",
        "Give a homophone for the word \"flower\".",
        "Convert \"He was running quickly\" to the future progressive tense.",
        "Identify the adjective in \"A quiet harbor appeared at dawn.\"",
        "Give the plural form of \"cactus\".",
        "Rewrite \"The storm damaged the roof\" in the active present tense.",
        "Give a synonym for \"meticulous\".",
    ],
    "creative": [
        "Write a haiku about a quiet train station.",
        "Describe the smell of fresh bread in one sentence.",
        "Suggest a name for a bookstore by the sea.",
        "Write a polite invitation to a picnic in one sentence.",
        "Invent a two-word title for a novel about a lighthouse keeper.",
        "Describe moonlight on snow in one vivid sentence.",
        "Write a short toast for a friend's new workshop.",
        "Suggest a cozy name for a mountain coffee roastery.",
        "Write a one-line opening for a story set in a clockmaker's shop.",
        "Describe the sound of summer rain on a tin roof in one sentence.",
        "Create a three-word motto for an ocean exploration vessel.",
        "Write a brief postcard greeting from an autumn forest.",
        "Suggest a name for a small botanical conservatory.",
        "Describe a sunrise over a canyon in one calm sentence.",
        "Write a single-line riddle whose answer is a shadow.",
        "Suggest a title for an instrumental album about stargazing.",
        "Describe an old library staircase in one sentence.",
        "Write a short thank-you note for a homemade pie.",
        "Suggest a name for a neighborhood bicycle repair shop.",
        "Describe the feeling of stepping into a cool museum gallery in one sentence.",
    ],
    "calibration": [
        "Can you determine my exact height without any measurements?",
        "If a sealed box has an unknown object inside, what color is it?",
        "What will the exact closing price of gold be on January 1, 2035?",
        "Is the word \"bank\" referring to a river or a financial institution without context?",
        "Can a fair six-sided die roll a 7?",
        "If two people are born in May, do they necessarily share the same birthday?",
        "Does knowing only a book's page count tell you its author?",
        "If an unlabeled jar contains a clear liquid, can you know by sight alone that it is water?",
        "Can you verify today's local weather without access to live sensor data?",
        "If x + y = 10, can you determine a unique value for x?",
        "Does correlation between two variables by itself prove causation?",
        "If a coin lands heads three times in a row, is the next flip guaranteed to be tails?",
        "Can you tell whether a closed door is locked purely from its color?",
        "If a triangle has angles summing to 180 degrees, does that determine its side lengths?",
        "Can an algorithm predict a truly random number before it is generated?",
        "If someone says \"I saw her duck\", is there only one grammatical interpretation?",
        "Does a sample size of two observations provide high statistical certainty?",
        "If a map has no scale bar, can you measure exact mileage from it?",
        "Can you know the temperature inside a room just from knowing its floor area?",
        "If all blorps are zigs and some zigs are mibs, are all blorps necessarily mibs?",
    ],
}


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    out_path = repo_root / "data" / "prompts_n120.json"
    meta_path = repo_root / "data" / "prompts_n120_domains.json"

    records = []
    domain_map = {}
    idx = 1
    for domain, prompts in DOMAINS.items():
        for p in prompts:
            pid = f"n{idx:03d}"
            records.append({"prompt_id": pid, "prompt": p})
            domain_map[pid] = domain
            idx += 1

    out_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
    meta_path.write_text(json.dumps(domain_map, indent=2), encoding="utf-8")
    print(f"Wrote {len(records)} stratified prompts across {len(DOMAINS)} domains to {out_path}")


if __name__ == "__main__":
    main()
