import torch
from tokenizers import Tokenizer

from microllm.model import MicroLLM, MicroConfig

CHECKPOINT = "microllm-checkpoint.pt"
TOKENIZER_PATH = "student_tokenizer/tokenizer.json"

# Choose the best available device.
if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

print(f"Loading MicroLLM on {device}...")

# Load checkpoint and its exact architecture.
checkpoint = torch.load(
    CHECKPOINT,
    map_location="cpu",
    weights_only=False
)

config = MicroConfig(**checkpoint["config"])
model = MicroLLM(config)
model.load_state_dict(checkpoint["model"])
model.to(device)
model.eval()

# Load tokenizer.
tokenizer = Tokenizer.from_file(TOKENIZER_PATH)
vocab = tokenizer.get_vocab()

eos_id = vocab.get("<eos>")

if eos_id is None:
    raise RuntimeError("Couldn't find the <eos> token in the tokenizer.")

print("MicroLLM loaded!")
print("Type 'exit' to quit.")
print("-" * 40)


def generate(prompt, max_new_tokens=60, temperature=0.9, top_k=20):
    encoded = tokenizer.encode(prompt)
    input_ids = encoded.ids[-config.max_seq_len:]

    generated = []

    for _ in range(max_new_tokens):
        x = torch.tensor(
            [input_ids],
            dtype=torch.long,
            device=device
        )

        with torch.inference_mode():
            logits, _ = model(x)

        next_logits = logits[0, -1, :] / temperature

        # Top-k sampling.
        if top_k > 0:
            values, _ = torch.topk(next_logits, min(top_k, next_logits.numel()))
            next_logits[next_logits < values[-1]] = float("-inf")

        probabilities = torch.softmax(next_logits, dim=-1)
        next_token = torch.multinomial(probabilities, num_samples=1).item()

        if next_token == eos_id:
            break

        generated.append(next_token)
        input_ids.append(next_token)

        if len(input_ids) >= config.max_seq_len:
            break

    return tokenizer.decode(generated)


history = ""

while True:
    try:
        user_message = input("\nYou: ").strip()
    except (KeyboardInterrupt, EOFError):
        print("\nGoodbye!")
        break

    if user_message.lower() in ("exit", "quit"):
        print("MicroLLM: Goodbye!")
        break

    if not user_message:
        continue

    history += f"<user>{user_message}<assistant>"

    response = generate(history)

    print(f"\nMicroLLM: {response}")

    history += response + "<eos>"

    # Keep recent conversation within the context window.
    history_ids = tokenizer.encode(history).ids
    if len(history_ids) > config.max_seq_len // 2:
        history = tokenizer.decode(history_ids[-(config.max_seq_len // 2):])

