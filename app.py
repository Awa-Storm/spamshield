import re
from flask import Flask, render_template, request
import joblib
from deep_translator import MyMemoryTranslator

app = Flask(__name__)
model = joblib.load("model/model.pkl")
SEUIL = 0.2
SEUIL_COUVERTURE = 0.5

tfidf = model.named_steps["tfidf"]
VOCAB = tfidf.vocabulary_
STOP = tfidf.get_stop_words() or set()

def couverture(texte):
    mots = [m for m in re.findall(r"\b\w\w+\b", texte.lower()) if m not in STOP]
    if not mots:
        return 0.0
    return sum(m in VOCAB for m in mots) / len(mots)

def traduire(texte):
    try:
        # MyMemory exige une langue source précise : on suppose du français
        return MyMemoryTranslator(source="fr-FR", target="en-GB").translate(texte[:450])
    except Exception:
        return None

@app.route("/", methods=["GET", "POST"])
def index():
    resultat = None
    message = ""
    if request.method == "POST":
        message = request.form.get("message", "").strip()[:1000]
        if message:
            texte, traduit = message, None
            if couverture(message) < SEUIL_COUVERTURE:
                t = traduire(message)
                if t and couverture(t) > couverture(message):
                    texte, traduit = t, t
            proba = model.predict_proba([texte])[0][1]
            couv = couverture(texte)
            resultat = {
                "spam": proba >= SEUIL,
                "proba": round(proba * 100, 1),
                "couv": round(couv * 100),
                "fiable": couv >= SEUIL_COUVERTURE,
                "traduit": traduit,
            }
    return render_template("index.html", message=message, resultat=resultat,
                           seuil=int(SEUIL * 100))

if __name__ == "__main__":
    app.run(debug=True)