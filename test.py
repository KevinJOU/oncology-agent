from oncology_agent_chain import FAISS_INDEX, CHUNKS_SOURCE, retrieve_hybrid

print("\n" + "="*70)
print("TEST HYBRID SEARCH")
print("="*70)

# Diagnostic
print(f"\n✅ Index chargé: {FAISS_INDEX is not None}")
print(f"✅ Chunks chargés: {len(CHUNKS_SOURCE) if CHUNKS_SOURCE else 0}")

# Test de recherche
if FAISS_INDEX and CHUNKS_SOURCE:
    print(f"\n📍 Test de recherche hybride sur 'OM-38':")
    results = retrieve_hybrid("OM-38", k=3, alpha=0.6)
    print(f"   ✅ Résultats: {len(results)} chunks retournés")
    
    if results and "Erreur:" not in str(results[0]):
        for i, chunk in enumerate(results, 1):
            preview = chunk[:80].replace('\n', ' ')
            print(f"   #{i}: {preview}...")
    else:
        print(f"   ❌ Erreur: {results[0][:100]}")
else:
    print("❌ Index ou chunks non chargés!")

print("\n" + "="*70)
