import json
import random
import argparse
from typing import List, Dict, Tuple


# Entity value templates (just the entity text, no context)
CREDIT_CARD_VALUES = [
    "4242 4242 4242 4242",
    "5555 5555 5555 4444",
    "4111 1111 1111 1111",
    "four two four two 4242 4242 4242",
    "five five five five 5555 5555 5555 4444",
]

PHONE_VALUES = [
    "9876543210",
    "5551234567",
    "nine eight seven six five four three two one zero",
    "five five five one two three four five six seven",
    "555-123-4567",
    "987-654-3210",
]

EMAIL_VALUES = [
    "ramesh dot sharma at gmail dot com",
    "john dot doe at gmail dot com",
    "priyanka dot verma at outlook dot com",
    "jane dot smith at yahoo dot com",
    "sarah dot jones at hotmail dot com",
    "ramesh.sharma@gmail.com",
    "john.doe@gmail.com",
    "priyanka.verma@outlook.com",
]

PERSON_NAME_VALUES = [
    "ramesh sharma",
    "priyanka verma",
    "john doe",
    "sarah jones",
    "michael brown",
    "emily davis",
    "david wilson",
    "lisa anderson",
    "robert taylor",
    "jennifer white",
]

DATE_VALUES = [
    "01 02 2024",
    "12 25 2023",
    "03 15 2024",
    "january first two thousand twenty four",
    "december twenty fifth two thousand twenty three",
    "march fifteenth two thousand twenty four",
    "12/25/2023",
    "01/02/2024",
]

CITY_VALUES = [
    "mumbai",
    "chennai",
    "bangalore",
    "delhi",
    "new york",
    "london",
    "paris",
    "tokyo",
    "sydney",
    "dubai",
]

LOCATION_VALUES = [
    "times square",
    "central park",
    "mumbai airport",
    "red fort",
    "gateway of india",
    "empire state building",
    "london bridge",
    "eiffel tower",
    "golden gate bridge",
    "statue of liberty",
]

# Context phrases for each entity type
CREDIT_CARD_CONTEXTS = [
    "my credit card number is",
    "card number is",
    "my card is",
    "the card number is",
]

PHONE_CONTEXTS = [
    "call me on",
    "my number is",
    "phone number is",
    "contact me at",
    "reach me at",
]

EMAIL_CONTEXTS = [
    "email is",
    "my email is",
    "email id is",
    "contact email is",
]

PERSON_NAME_CONTEXTS = [
    "my name is",
    "i am",
    "this is",
    "name is",
]

DATE_CONTEXTS = [
    "i will travel on",
    "the date is",
    "on",
    "date is",
]

CITY_CONTEXTS = [
    "i live in",
    "i am from",
    "located in",
    "based in",
]

LOCATION_CONTEXTS = [
    "near",
    "at",
    "visit",
    "located at",
]

# No-entity sentences (negative examples)
NO_ENTITY_SENTENCES = [
    "hello how are you today",
    "thank you for calling",
    "i hope you are doing well",
    "have a nice day",
    "that sounds good to me",
    "i understand what you mean",
    "let me think about that",
    "can you help me with this",
    "i appreciate your assistance",
    "what time is it now",
    "the weather is nice today",
    "i like this place",
    "that is interesting",
    "i agree with you",
    "sounds like a plan",
]

# Connector phrases
CONNECTORS = ["and", "also", "plus", "then"]


def generate_utterance_with_entities(num_entities: int, entity_configs: Dict) -> Tuple[str, List[Dict]]:
    """Generate an utterance with specified number of entities."""
    entity_types = list(entity_configs.keys())
    selected_types = random.sample(entity_types, min(num_entities, len(entity_types)))
    random.shuffle(selected_types)

    text_parts = []
    entities = []
    current_pos = 0

    for i, entity_type in enumerate(selected_types):
        # Add connector if not first entity
        if i > 0 and random.random() > 0.4:
            connector = random.choice(CONNECTORS)
            text_parts.append(connector)
            current_pos += len(connector) + 1  # +1 for space

        # Get context and value
        config = entity_configs[entity_type]
        context = random.choice(config["contexts"])
        value = random.choice(config["values"])

        # Build the phrase
        if context:
            phrase = f"{context} {value}"
        else:
            phrase = value

        # Add to text
        text_parts.append(phrase)

        # Calculate entity span
        # Find where the value starts in the phrase
        if context:
            entity_start_in_phrase = len(context) + 1  # +1 for space
        else:
            entity_start_in_phrase = 0

        entity_start = current_pos + entity_start_in_phrase
        entity_end = entity_start + len(value)

        entities.append({
            "start": entity_start,
            "end": entity_end,
            "label": entity_type
        })

        current_pos += len(phrase) + 1  # +1 for space

    text = " ".join(text_parts)

    return text, entities


def generate_data(num_examples: int, output_file: str, start_id: int = 1):
    """Generate synthetic training data."""
    entity_configs = {
        "CREDIT_CARD": {
            "values": CREDIT_CARD_VALUES,
            "contexts": CREDIT_CARD_CONTEXTS
        },
        "PHONE": {
            "values": PHONE_VALUES,
            "contexts": PHONE_CONTEXTS
        },
        "EMAIL": {
            "values": EMAIL_VALUES,
            "contexts": EMAIL_CONTEXTS
        },
        "PERSON_NAME": {
            "values": PERSON_NAME_VALUES,
            "contexts": PERSON_NAME_CONTEXTS
        },
        "DATE": {
            "values": DATE_VALUES,
            "contexts": DATE_CONTEXTS
        },
        "CITY": {
            "values": CITY_VALUES,
            "contexts": CITY_CONTEXTS
        },
        "LOCATION": {
            "values": LOCATION_VALUES,
            "contexts": LOCATION_CONTEXTS
        },
    }

    examples = []

    # 10-15% negative examples (no entities)
    num_negative = int(num_examples * 0.12)
    num_with_entities = num_examples - num_negative

    # Generate examples with entities
    for i in range(num_with_entities):
        # Vary number of entities (1-4)
        num_entities = random.choices([1, 2, 3, 4], weights=[0.3, 0.4, 0.2, 0.1])[0]
        text, entities = generate_utterance_with_entities(num_entities, entity_configs)

        examples.append({
            "id": f"utt_{start_id + i:04d}",
            "text": text,
            "entities": entities
        })

    # Generate negative examples
    for i in range(num_negative):
        text = random.choice(NO_ENTITY_SENTENCES)
        examples.append({
            "id": f"utt_{start_id + num_with_entities + i:04d}",
            "text": text,
            "entities": []
        })

    # Shuffle examples
    random.shuffle(examples)

    # Write to file
    with open(output_file, "w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    print(f"Generated {num_examples} examples in {output_file}")
    print(f"  - With entities: {num_with_entities}")
    print(f"  - Without entities: {num_negative}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_examples", type=int, default=750, help="Number of training examples (500-1000)")
    parser.add_argument("--dev_examples", type=int, default=150, help="Number of dev examples (100-200)")
    parser.add_argument("--train_file", default="data/train.jsonl")
    parser.add_argument("--dev_file", default="data/dev.jsonl")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)

    # Generate training data
    generate_data(args.train_examples, args.train_file, start_id=1)

    # Generate dev data
    generate_data(args.dev_examples, args.dev_file, start_id=1001)


if __name__ == "__main__":
    main()
