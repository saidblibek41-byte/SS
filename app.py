from flask import Flask, render_template, request, jsonify
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import re
import unicodedata
import os

app = Flask(__name__, template_folder='templates', static_folder='static')
app.config['JSON_AS_ASCII'] = False

# Base FAQ (Mise à jour selon le nouveau fichier)
faq_data = {
    "horaires": "Nos horaires sont du lundi au vendredi de 9h à 18h.",
    "livraison": "La livraison prend généralement entre 3 et 5 jours ouvrables.",
    "paiement": "Nous acceptons les paiements par carte edahabiya et Baridimob.",
    "remboursement": "Vous pouvez demander un remboursement sous 30 jours après l'achat.",
    "contact": "Vous pouvez nous contacter à MOHBOUKHALFA@BOUKHALFA.dz.",
    "adresse": "Notre siège est situé au Zhun Sud lot n°9, BOUKHALFA, Tizi Ouzou.",
    "services": "Nous proposons des services de vente en ligne, support client et conseils personnalisés.",
    "carriere": "Vous pouvez consulter nos offres d'emploi sur notre site web https://telecom.electronique.com",
    "partenariat": "Pour les demandes de partenariat, contactez-nous à partenariat@telecom.electronique.com."
}

# Liste des questions à afficher (Mise à jour selon le nouveau fichier)
questions = [
    "Horaires d'ouverture",
    "Livraison",
    "Paiement",
    "Remboursement / retour",
    "Contact / support",
    "Adresse de l'entreprise",
    "Services proposés",
    "Carrières",
    "Partenariat"
]

faq_keys = list(faq_data.keys())
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform([q.lower() for q in questions])

def normalize(text):
    text = unicodedata.normalize('NFD', text).encode('ascii', 'ignore').decode('utf-8')
    return re.sub(r'[^a-z0-9]', '', text.lower())

@app.route('/')
def index():
    return render_template('index.html', questions=questions)

@app.route('/ask', methods=['POST'])
def ask():
    data = request.get_json()
    if not data:
        return jsonify({"type": "error", "message": "Données JSON manquantes."}), 400
        
    user_input = data.get('message', '').lower()
    
    # Phrase clé pour le menu
    phrase_cle = "je voudrais avoir des informations sur l'entreprise"
    
    # Check for match with the key phrase
    norm_input = normalize(user_input)
    norm_key = normalize(phrase_cle)
    
    if norm_key in norm_input or ("information" in norm_input and "entreprise" in norm_input):
        return jsonify({
            "type": "menu",
            "message": "Voici les informations que vous pouvez demander :",
            "options": questions
        })
    
    # Recherche par similarité
    user_vec = vectorizer.transform([user_input])
    similarities = cosine_similarity(user_vec, X).flatten()
    best_index = similarities.argmax()
    max_sim = similarities[best_index]
    
    if max_sim > 0.3:
        cle = faq_keys[best_index]
        return jsonify({
            "type": "answer",
            "suggestion": questions[best_index],
            "answer": faq_data[cle]
        })
    else:
        return jsonify({
            "type": "error",
            "message": "Je ne suis pas sûr de comprendre. Essayez de demander : 'je voudrais avoir des informations sur l'entreprise' ou posez une question sur nos services."
        })

if __name__ == '__main__':
    app.run(debug=False)

# Export pour Vercel
wsgi_app = app
