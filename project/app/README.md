# app/

The UI (Streamlit or Gradio), built in December–January. It calls only `answer(question, role)`.

When a question has no answer the user may see, it shows: *"I couldn't find an answer in the documents available to your role."* It never says that a restricted document exists, because confirming one exists is itself a leak.
