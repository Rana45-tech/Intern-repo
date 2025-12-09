import json, re, random
from pathlib import Path

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    SKLEARN_AVAILABLE = True
except Exception:
    SKLEARN_AVAILABLE = False

INTENTS_PATH = Path("intents.json")

class SimpleChatbot:
    def __init__(self, intents_path=INTENTS_PATH, use_nlp=True):
        self.data = json.loads(intents_path.read_text())
        self.intents = {it["tag"]: it for it in self.data["intents"]}
        self.rules = self._build_rule_index()
        self.use_nlp = use_nlp and SKLEARN_AVAILABLE
        if self.use_nlp:
            self._build_nlp_index()

    def _build_rule_index(self):
        rules = []
        for tag, it in self.intents.items():
            for pat in it.get("patterns", []):
                # generate a simple regex for exact phrase / keywords
                escaped = re.escape(pat.strip().lower())
                rules.append((re.compile(r"\b" + escaped + r"\b"), tag))
        return rules

    def _build_nlp_index(self):
        # Flatten patterns into list for vectorization
        self.pattern_texts = []
        self.pattern_tags = []
        for tag, it in self.intents.items():
            for p in it.get("patterns", []):
                self.pattern_texts.append(p)
                self.pattern_tags.append(tag)
        self.vectorizer = TfidfVectorizer(ngram_range=(1,2)).fit(self.pattern_texts)
        self.pattern_vecs = self.vectorizer.transform(self.pattern_texts)

    def rule_match(self, text):
        t = text.lower()
        for regex, tag in self.rules:
            if regex.search(t):
                return tag
        keywords_map = {
            "billing_issue": ["charge", "charged", "billing", "invoice", "unauthorized"],
            "refund_policy": ["refund", "money back", "return"],
            "cancel_order": ["cancel", "cancellation", "unsubscribe"],
            "hours": ["hours", "open", "opening", "when are you open", "business hours"]
        }
        for tag, kws in keywords_map.items():
            for kw in kws:
                if kw in t:
                    return tag
        return None

    def nlp_match(self, text, threshold=0.45):
        if not self.use_nlp:
            return None, 0.0
        qv = self.vectorizer.transform([text])
        sims = cosine_similarity(qv, self.pattern_vecs)[0]
        best_idx = sims.argmax()
        best_score = float(sims[best_idx])
        best_tag = self.pattern_tags[best_idx] if best_score >= threshold else None
        return best_tag, best_score

    def respond(self, text):
        # 1) rule based
        tag = self.rule_match(text)
        if tag:
            return random.choice(self.intents[tag]["responses"])
        # 2) nlp fallback
        if self.use_nlp:
            tag2, score = self.nlp_match(text)
            if tag2:
                return random.choice(self.intents[tag2]["responses"]) + f"  (matched {tag2}, score={score:.2f})"
        # 3) fallback
        return random.choice(self.intents["fallback"]["responses"])

if __name__ == "__main__":
    print("Simple Customer-Service Bot (type 'quit' to exit)\n")
    bot = SimpleChatbot()
    while True:
        user = input("You: ").strip()
        if user.lower() in ("quit", "exit"):
            print("Bot:", random.choice(bot.intents["goodbye"]["responses"]))
            break
        print("Bot:", bot.respond(user))
