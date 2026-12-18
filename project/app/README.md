# HR Knowledge Management System

From the repository root, run:

```powershell
uv run --all-packages --extra local --extra hr-agent --extra hr-ui python -m streamlit run project\pipeline\hr_kms_ui.py --server.address 127.0.0.1
```

Choose a role to start a session, then select a search method and ask questions.
The same role is passed to `answer(question, role)` for every question in that
session. The chat displays the answer and citations. Choosing "Change role"
clears the chat and starts a new role selection.

**Local testing only:** selecting a role is not authentication. Anyone with
access to the app can select a privileged role, so do not expose it to other
users or networks. The server command above binds to the local machine only.

The app uses `USE_REAL_LLM` and model settings from `project/config.py`. For
real answers, set `USE_REAL_LLM = True` and put `VECTOR_PROXY_API_KEY` in the
repository's git-ignored `.env`. Real model calls can incur charges. The first
question may take longer while the index and models load.

When an answer is unavailable, the app displays the pipeline's standard
abstention message without revealing whether a restricted document exists.
