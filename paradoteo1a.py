

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# Φορτώνω το T5-base μοντέλο από το Hugging Face
tokenizer = AutoTokenizer.from_pretrained("t5-base")
model = AutoModelForSeq2SeqLM.from_pretrained("t5-base")

# Αυτές είναι οι δύο αρχικές προτάσεις
sentences = [
    "Thank your message to show our words to the doctor, as his next contract checking, to all of us.",
    "During our final discuss, I told him about the new submission — the one we were waiting since last autumn, but the updates was confusing as it not included the full feedback from reviewer or maybe editor?"
]

# για ανακατασκευή πρότασης
def rewrite_sentence(text):
    input_text = "paraphrase: " + text
    tokens = tokenizer.encode(input_text, return_tensors="pt")

    # Παράγω νέα πρόταση με beam search
    output_tokens = model.generate(tokens, max_length=100, num_beams=5)
    rewritten = tokenizer.decode(output_tokens[0], skip_special_tokens=True)

    return rewritten

# Εκτέλεση
for i, original in enumerate(sentences):
    new_version = rewrite_sentence(original)

    print(f"Πρόταση {i+1}:")
    print("Αρχικό:", original)
    print("Ανακατασκευή:", new_version)
