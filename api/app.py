import os
import sys
from uuid import uuid4

from flask import Flask, Response, jsonify, request, session
from flask_cors import CORS
from werkzeug.utils import secure_filename
import pathlib

app = Flask(__name__, static_folder="../frontend/build", static_url_path="/")
CORS(app)

# app.secret_key = os.environ.get("FLASK_SECRET_KEY") or "cb88c0fd-ba49-42c5-bfa9-3d6ffb460874"
# app.config.update(
#     SESSION_COOKIE_SAMESITE='None',
#     SESSION_COOKIE_SECURE=True,
# )
# app.config.from_object(__name__)
# Session(app)


@app.route("/")
def api_index():
    return app.send_static_file("index.html")

@app.route("/api/chat", methods=["POST"])
def api_chat():
    request_json = request.get_json()
    question = request_json.get("question")
    if question is None:
        return jsonify({"msg": "Missing question from request JSON"}), 400

    session_id = request.args.get("session_id", str(uuid4()))
    # Import lazily to avoid importing heavy dependencies at module load time
    # Use LangGraph-based router to select a tool (RAG or others)
    from langgraph_flow import handle_question_router

    return Response(handle_question_router(question, session_id), mimetype="text/event-stream")


@app.cli.command()
def create_index():
    """Create or re-create the Elasticsearch index."""
    basedir = os.path.abspath(os.path.dirname(__file__))
    sys.path.append(f"{basedir}/../")

    from data import index_data

    index_data.main()


from session_store import add_documents_to_session
from loaders import load_path
@app.route('/api/upload', methods=['POST'])
def api_upload():
    uploaded = request.files.getlist('files')
    if not uploaded:
        return jsonify({'message': 'No files provided'}), 400

    # session_id must match the one you pass to /api/chat

    save_dir = pathlib.Path(__file__).resolve().parents[1] / 'data' / 'uploads' / 'files'
    save_dir.mkdir(parents=True, exist_ok=True)

    saved = []
    total_chunks = 0
    for f in uploaded:
        filename = secure_filename(f.filename or "")
        if not filename:
            continue
        dest = save_dir / filename
        f.save(str(dest))
        saved.append(filename)

        # Load → chunk → embed → add to session’s Chroma
        docs = load_path(dest)
        # Ensure source path stays in metadata for citations/links
        for d in docs:
            d.metadata = {**d.metadata, "source": str(dest)}
        total_chunks += add_documents_to_session(docs)

    return jsonify({
        'message': f'Saved {len(saved)} file(s); indexed {total_chunks} chunks for this session',
        'files': saved,
    })



if __name__ == "__main__":
    app.run(host="0.0.0.0", port=4000, debug=False)
