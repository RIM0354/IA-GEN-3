# TP 3 : RAG multimodal agentique

Application **RAG (Retrieval-Augmented Generation) multimodale et agentique** qui extrait, indexe et interroge
de façon autonome le texte et les images de l'article *Attention Is All You Need* (Vaswani et al., 2017).

Notebook : [`rag_multimodal_agentique.ipynb`](rag_multimodal_agentique.ipynb)

## Étapes

1. **Extraction** du texte (par page puis en fragments) et des images du PDF avec PyMuPDF.
2. **Embeddings** texte et image dans un espace latent commun avec CLIP ViT-B-32 (open_clip), vecteurs normalisés.
3. **Indexation** dans ChromaDB (distance cosinus), identifiant de document SHA-256, métadonnées (type, page, chemin, légende).
4. **Recherche multimodale** par similarité cosinus avec une requête texte ou image.
5. **Outil agentique** `retriever_tool` (nom, description et schéma d'arguments pour guider le LLM).
6. **Agent ReAct** avec LangGraph : MIND (LLM) + BODY (outil), graphe composé et compilé.
7. **Tests** : salutation, question textuelle, requête hybride, image en entrée, recherche en plusieurs étapes, chiffres, information absente.

## LLM utilisé

Modèles open source locaux via **Ollama**, gratuits et sans clé API :

- `qwen2.5:3b` : cerveau de l'agent (appels d'outils) ;
- `qwen2.5vl:3b` : modèle vision pour lire les figures dans le RAG classique.

## Lancer le notebook

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
ollama pull qwen2.5:3b
ollama pull qwen2.5vl:3b
```

Placer l'article (arXiv 1706.03762) dans `pdfs/attention is all you need.pdf`, puis exécuter le notebook.
