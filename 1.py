from transformers import pipeline

#Τα δύο κείμενα
text1 = """Today is our dragon boat festival, in our Chinese culture, to celebrate it with all safe and great in our lives. Hope you too, to enjoy it as my deepest wishes.

Thank your message to show our words to the doctor, as his next contract checking, to all of us.

I got this message to see the approved message. In fact, I have received the message from the professor a couple of days ago. I really appreciate the full support of the professor for our Springer proceedings publication.
"""

text2 = """During our final discuss, I told him about the new submission — the one we were waiting since last autumn, but the updates were confusing as it did not include the full feedback from the reviewer or the editor.

Anyway, I believe the team, although a bit delayed and with less communication in recent days, really tried their best for the paper and the cooperation. We should all be grateful for the acceptance and the effort, until the Springer link finally came last week.

Also, kindly remind me please if the doctor still plans to edit the acknowledgments section before sending it again. I didn’t see a final version yet, or maybe I missed it - I apologize if so.

Overall, let us make sure all are safe and celebrate the outcome with strong coffee and future goals.
"""

#Pipelines
grammar_corrector = pipeline(
    "text2text-generation",
    model="vennify/t5-base-grammar-correction"
)

paraphraser = pipeline(
    "text2text-generation",
    model="ramsrigouthamg/t5_paraphraser"
)

general_rewriter = pipeline(
    "text2text-generation",
    model="google/flan-t5-base"
)

# Συναρτήσεις
def reconstruct_with_grammar(text):
    out = grammar_corrector("fix: " + text, max_length=512)
    return out[0]["generated_text"]

def reconstruct_with_paraphrase(text):
    out = paraphraser("paraphrase: " + text + " </s>", max_length=512)
    return out[0]["generated_text"]

def reconstruct_with_llm(text):
    prompt = "Rewrite this text clearly and correctly without changing its meaning:\n" + text
    out = general_rewriter(prompt, max_length=512)
    return out[0]["generated_text"]

# Εφαρμογή στα δύο κείμενα
results = {}

for name, txt in {"text1": text1, "text2": text2}.items():
    print(f"\n-- {name.upper()} --\n")
    
    grammar = reconstruct_with_grammar(txt)
    paraphrase = reconstruct_with_paraphrase(txt)
    rewrite = reconstruct_with_llm(txt)

    results[name] = {
        "grammar": grammar,
        "paraphrase": paraphrase,
        "rewrite": rewrite
    }

    print("\n--- Grammar Correction ---\n", grammar)
    print("\n--- Paraphrasing ---\n", paraphrase)
    print("\n--- LLM Rewrite ---\n", rewrite)
