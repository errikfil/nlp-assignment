from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

# 1. Οι έξι προτάσεις που θα συγκρίνω
# ------------------------------------

sentences = [
    # Original 1
    "Thank your message to show our words to the doctor, as his next contract checking, to all of us.",

    # Manual 1 (από το 1Α)
    "Thank you for conveying our message to the doctor in preparation for his upcoming contract review on behalf of all of us.",

    # Automatic 1 (paraphrasing από το 1Β)
    "Today is our dragon boat festival, in our Chinese culture, to celebrate it with all safe and great in our lives. Hope you too, to enjoy it as my deepest wishes. Thank your message to show our words to the doctor, as his next contract checking, to all of us. In fact, I have received the message from the professor a couple of days ago.",

    # Original 2
    "During our final discuss, I told him about the new submission — the one we were waiting since last autumn, but the updates were confusing as it did not include the full feedback from the reviewer or the editor.",

    # Manual 2 (1Α)
    "During our final discussion, I informed him about the new submission—the one we had been waiting for since last autumn—but the updates were confusing because they did not include the complete feedback from the reviewer or the editor.",

    # Automatic 2 (paraphrasing από 1Β)
    "I told him about the new submission — the one we were waiting since last autumn, but the updates were confusing as it did not include the full feedback from the reviewer or the editor. Anyway, I believe the team really tried their best for the paper and the cooperation."
]


# 2. Φόρτωση μοντέλου για sentence embeddings
# -----------------------------------------

model = SentenceTransformer("all-MiniLM-L6-v2")

# Υπολογίζω τα embeddings και τα κρατάω σε μια μεταβλητή
embeddings = model.encode(sentences)


# 3. Υπολογισμός cosine similarity
# --------------------------------
similarity_matrix = cosine_similarity(embeddings)

print("Πίνακας ομοιότητας (Cosine Similarity):")
print(similarity_matrix)
print("\n")


# 4. PCA για οπτική αναπαρασταση των αποστασεων
# ---------------------------------------------

pca = PCA(n_components=2)
points_2d = pca.fit_transform(embeddings)
# Σχεδιάζω τα σημεία
plt.figure(figsize=(8, 6))
plt.scatter(points_2d[:, 0], points_2d[:, 1])
labels = ["Orig1", "Manual1", "Auto1", "Orig2", "Manual2", "Auto2"]
# Βάζω και μικρές ετικέτες στα σημεία
for i, label in enumerate(labels):
    plt.annotate(label, (points_2d[i, 0], points_2d[i, 1]))

plt.title("PCA Visualization of Sentence Embeddings")
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.grid(True)
plt.show()
