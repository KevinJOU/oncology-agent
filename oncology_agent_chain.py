from dotenv import load_dotenv
import os
import faiss, numpy as np, openai
from pathlib import Path
import json
import textwrap
from rank_bm25 import BM25Okapi

# ========================================================================
# SECTION 1: CLASSE HYBRIDSEARCHER
# ========================================================================

class HybridSearcher:
    def __init__(self, chunks, index, embed_func, top_k=8):
        self.chunks = chunks
        self.index = index
        self.embed_func = embed_func
        self.top_k = top_k
        
        # BM25 pour recherche lexicale
        tokenized_chunks = [chunk.lower().split() for chunk in chunks]
        self.bm25 = BM25Okapi(tokenized_chunks)
    
    def lexical_search(self, query: str):
        """Recherche lexicale avec BM25."""
        query_tokens = query.lower().split()
        scores = self.bm25.get_scores(query_tokens)
        top_indices = np.argsort(scores)[-self.top_k:][::-1]
        return {
            'indices': top_indices,
            'scores': scores[top_indices]
        }
    
    def semantic_search(self, query: str):
        """Recherche sémantique avec FAISS."""
        query_vector = np.asarray(self.embed_func([query])[0], dtype=np.float32).reshape(1, -1)
        faiss.normalize_L2(query_vector)
        distances, indices = self.index.search(query_vector, self.top_k)
        return {
            'indices': indices[0],
            'scores': distances[0]
        }
    
    def hybrid_search(self, query: str, alpha=0.4):
        """Combine lexical + semantic search."""
        lex_result = self.lexical_search(query)
        lex_indices = lex_result['indices']
        lex_scores = lex_result['scores']
        lex_scores_norm = (lex_scores - lex_scores.min()) / (lex_scores.max() - lex_scores.min() + 1e-10)
        
        sem_result = self.semantic_search(query)
        sem_indices = sem_result['indices']
        sem_scores = sem_result['scores']
        sem_scores_norm = (sem_scores - sem_scores.min()) / (sem_scores.max() - sem_scores.min() + 1e-10)
        
        combined_results = {}
        
        for idx, score in zip(lex_indices, lex_scores_norm):
            combined_results[idx] = alpha * score
        
        for idx, score in zip(sem_indices, sem_scores_norm):
            if idx in combined_results:
                combined_results[idx] = alpha * combined_results[idx] + (1 - alpha) * score
            else:
                combined_results[idx] = (1 - alpha) * score
        
        sorted_results = sorted(combined_results.items(), key=lambda x: x[1], reverse=True)
        
        results = []
        for idx, score in sorted_results[:self.top_k]:
            results.append({
                'chunk': self.chunks[idx],
                'index': idx,
                'score': score
            })
        
        return results


# ========================================================================
# SECTION 2: CONFIGURATION
# ========================================================================

DOCS_DIR        = Path("C:\\Users\\kjoub\\Documents\\Formation_Data\\DU\\GEN AI\\PROJETS\\Codes")
EMBED_MODEL     = "text-embedding-3-small"
TOP_K           = 8
INDEX_PATH      = DOCS_DIR / "faiss.index"
META_PATH       = DOCS_DIR / "faiss.index.meta.json"

# Configuration OpenAI
from dotenv import load_dotenv
import os
import openai

load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

if OPENAI_API_KEY:
    openai.api_key = OPENAI_API_KEY
    print("✅ Clé OpenAI chargée depuis .env")
else:
    print("❌ OPENAI_API_KEY manquante")


# ========================================================================
# SECTION 3: FONCTION EMBED
# ========================================================================

def embed(texts: list[str]) -> list[list[float]]:
    """Génère les embeddings pour les textes donnés."""
    try:
        res = openai.embeddings.create(model=EMBED_MODEL, input=texts)
        return [d.embedding for d in res.data]
    except Exception as e:
        print(f"Erreur d'embedding: {e}. Vérifiez la clé API.")
        return [[]]


# ========================================================================
# SECTION 4: CHARGEMENT DE L'INDEX FAISS
# ========================================================================

def load_faiss_store():
    """Charge l'index FAISS et les chunks de métadonnées."""
    try:
        index = faiss.read_index(str(INDEX_PATH))
        with open(META_PATH, 'r', encoding='utf-8') as f:
            chunks = json.loads(f.read())
        print(f"✅ Index FAISS chargé avec {len(chunks)} chunks ({index.ntotal} vecteurs).")
        return index, chunks
    except FileNotFoundError:
        print(f"❌ ERREUR: Fichiers d'index non trouvés:")
        print(f"   - {INDEX_PATH} (existe: {INDEX_PATH.exists()})")
        print(f"   - {META_PATH} (existe: {META_PATH.exists()})")
        print(f"   → Exécutez d'abord RAG2.ipynb pour créer l'index.")
        return None, None
    except Exception as e:
        print(f"❌ ERREUR lors du chargement de l'index: {e}")
        return None, None


# ← CHARGER L'INDEX (AVANT l'initialisation hybrid_searcher)
FAISS_INDEX, CHUNKS_SOURCE = load_faiss_store()

print("-" * 70)


# ========================================================================
# SECTION 5: INITIALISATION HYBRID_SEARCHER
# ========================================================================

hybrid_searcher = None

if FAISS_INDEX and CHUNKS_SOURCE:
    hybrid_searcher = HybridSearcher(
        chunks=CHUNKS_SOURCE,
        index=FAISS_INDEX,
        embed_func=embed,
        top_k=TOP_K
    )
    print("✅ HybridSearcher initialisé")
else:
    print("❌ HybridSearcher non initialisé (index manquant)")


# ========================================================================
# SECTION 6: FONCTION RETRIEVE_HYBRID
# ========================================================================

def retrieve_hybrid(query: str, k: int = TOP_K, alpha: float = 0.7) -> list[str]:
    """Recherche hybride lexicale + sémantique."""
    if hybrid_searcher is None:
        return ["Erreur: Recherche hybride non initialisée."]
    
    results = hybrid_searcher.hybrid_search(query, alpha=alpha)
    
    print(f"\n[HYBRID SEARCH] Requête: '{query}'")
    print(f"[HYBRID SEARCH] Top {k} résultats:")
    for i, result in enumerate(results[:k], 1):
        preview = result['chunk'][:80].replace('\n', ' ')
        print(f"  #{i} (Chunk {result['index']}): Score={result['score']:.4f} | {preview}...")
    
    return [result['chunk'] for result in results[:k]]


# ========================================================================
# SECTION 7: IMPORTS LANGCHAIN
# ========================================================================

from langchain_openai import ChatOpenAI
from langchain.tools import Tool
from langchain.agents import initialize_agent, AgentType
from langchain.memory import ConversationBufferWindowMemory
from langchain.prompts import MessagesPlaceholder


# ========================================================================
# SECTION 8: OUTILS ONCOLOGIE
# ========================================================================

def recherche_corpus_oncologie(query: str) -> str:
    """[Outil 1: Recherche Hybride]"""
    if FAISS_INDEX is None or CHUNKS_SOURCE is None:
        return "Index non disponible."
    
    # Utiliser recherche hybride avec alpha=0.6 pour favoriser lexical
    context_chunks = retrieve_hybrid(query, k=TOP_K * 2, alpha=0.6)
    
    unique_chunks = []
    for chunk in context_chunks:
        if chunk not in unique_chunks:
            unique_chunks.append(chunk)
    unique_chunks = unique_chunks[:TOP_K]
    
    if not unique_chunks or "Erreur:" in str(unique_chunks[0]):
        return "Aucune information trouvée."
    
    context_block = "\n---\n".join(
        f"Document ({i+1}):\n{chunk}"
        for i, chunk in enumerate(unique_chunks)
    )
    
    return (
        "📄 RÉSULTATS (Recherche Hybride):\n"
        f"{context_block}\n\n"
        "Répondez en vous basant sur ces informations."
    )


def codification_cim10(diagnostic: str) -> str:
    """[Outil 2: Codificateur CIM-10]"""
    if "cancer du sein triple négatif" in diagnostic.lower():
        return "Code CIM-10: C50.9 (Tumeur maligne du sein, siège non précisé). Code de procédure potentiel: Mastectomie (CO-37) ou Tumorectomie (CO-02)."
    elif "carcinose péritonéale" in diagnostic.lower():
        return "Code CIM-10: C78.6 (Métastase secondaire du péritoine). Code CCAM associé: Chirurgie de Cytoréduction avec CHIP."
    elif "cancer de la prostate haut risque" in diagnostic.lower():
        return "Code CIM-10: C61 (Tumeur maligne de la prostate). Classification Gleason nécessaire pour la précision."
    else:
        return f"❌ Code CIM-10 non trouvé pour '{diagnostic}'. Diagnostic trop vague ou hors base de codage simulée."


def verificateur_protocole_oncologique(diagnostic_et_traitement: str) -> str:
    """[Outil 3: Vérificateur de Protocoles Oncologiques]"""
    if "prostate" in diagnostic_et_traitement.lower() and "78 gy" in diagnostic_et_traitement.lower():
        return "✅ Conformité Protocole: La dose de 78 Gy en 39 fractions (haut risque) est un standard acceptable de radiothérapie curative."
    elif "triple négatif" in diagnostic_et_traitement.lower() and "carboplatine" in diagnostic_et_traitement.lower():
        return "✅ Conformité Protocole: L'utilisation de Carboplatine en néoadjuvant pour le cancer du sein triple négatif est conforme aux standards ESMO/NCCN."
    elif "chip" in diagnostic_et_traitement.lower() and "carcinose" in diagnostic_et_traitement.lower():
        return "✅ Conformité Protocole: La Cytoréduction Complète (CRS) avec CHIP est le standard de traitement pour la carcinose péritonéale sélectionnée."
    else:
        return f"⚠️  Conformité Protocole: '{diagnostic_et_traitement}' - Plausible ou nécessite vérification manuelle approfondie."


# ========================================================================
# SECTION 9: INITIALISATION AGENT LANGCHAIN
# ========================================================================

tools = [
    Tool(
        name="Recherche Corpus Oncologie (RAG)",
        func=recherche_corpus_oncologie,
        description=(
            "🔍 INDISPENSABLE pour TROUVER des informations factuelles dans les comptes rendus.\n"
            "Utiliser pour obtenir: diagnostics, chimiothérapies (ex: FOLFIRI), "
            "doses de radiothérapie (ex: 78 Gy), numéros de dossier (ex: OM-38), résultats cliniques."
        )
    ),
    Tool(
        name="Codificateur CIM-10",
        func=codification_cim10,
        description=(
            "📋 Convertir un NOM DE DIAGNOSTIC en code standardisé (ex: 'cancer du sein' → C50.9).\n"
            "NE PAS utiliser pour chercher un diagnostic."
        )
    ),
    Tool(
        name="Vérificateur de Protocoles Oncologiques",
        func=verificateur_protocole_oncologique,
        description=(
            "✓ VÉRIFIER LA CONFORMITÉ d'un traitement recommandé.\n"
            "Nécessite DEUX informations: le DIAGNOSTIC et le TRAITEMENT.\n"
            "NE PAS utiliser pour chercher quel traitement a été donné."
        )
    )
]

llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0,
    request_timeout=60, 
    openai_api_key=OPENAI_API_KEY
)

memory = ConversationBufferWindowMemory(
    memory_key="chat_history",
    return_messages=True,
    k=5
)

agent_kwargs = {
    "extra_prompt_messages": [MessagesPlaceholder(variable_name="chat_history")],
}

oncology_agent = initialize_agent(
    tools=tools,
    llm=llm,
    agent_type=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
    verbose=False,
    memory=memory,
    agent_kwargs=agent_kwargs,
    handle_parsing_errors=True,
    max_iterations=5,
    early_stopping_method="generate"
)

print("✅ Agent Oncologique initialisé avec succès.")
print(f"📊 Configuration finale:")
print(f"   - TOP_K: {TOP_K}")
print(f"   - Mémoire: Dernières 5 interactions")
print(f"   - Outils: {len(tools)} (RAG + CIM-10 + Protocoles)")
print(f"   - Index chargé: {FAISS_INDEX is not None}")
print("="*70)