# chainlit_app.py

import chainlit as cl
from oncology_agent_chain import oncology_agent # Importez l'agent créé dans le notebook

@cl.on_chat_start
async def on_chat_start():
    # Enregistrer l'agent dans la session Chainlit
    cl.user_session.set("agent", oncology_agent)
    await cl.Message(content="🤖 Bienvenue ! Je suis l'Agent Oncologique. Posez-moi des questions sur les CR (RAG), la codification (CIM-10) ou la conformité des protocoles.").send()

@cl.on_message
async def on_message(message: cl.Message):
    # Récupérer l'agent de la session
    agent = cl.user_session.get("agent")

    # Exécuter l'agent de manière asynchrone
    # Nous utilisons cl.make_async pour appeler la méthode synchrone `invoke` de l'agent.
    result = await cl.make_async(agent.invoke)(
        {"input": message.content}
    )

    # Afficher la réponse finale
    final_answer = result.get("output") if isinstance(result, dict) else result
    
    await cl.Message(content=final_answer).send()