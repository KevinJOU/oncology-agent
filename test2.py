from pypdf import PdfReader

reader = PdfReader("C:\\Users\\kjoub\\Documents\\Formation_Data\\DU\\GEN AI\\PROJETS\\Codes\\RAG_Data\\Donnees.pdf")
text = "".join(page.extract_text() for page in reader.pages)

# Chercher OM-38
if "OM-38" in text:
    print("✅ OM-38 trouvé dans le PDF")
    idx = text.find("OM-38")
    print(text[idx-100:idx+200])
else:
    print("❌ OM-38 N'EXISTE PAS dans le PDF!")
