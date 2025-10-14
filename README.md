# Elastic Chatbot RAG App

This is a sample app that combines Elasticsearch, Langchain and a number of different LLMs to create a chatbot experience with ELSER with your own private data.

**Requires at least 8.11.0 of Elasticsearch.**

![Screenshot of the sample app](./app-demo.gif)

## Make your .env file

Copy [env.example](env.example) to `.env` and fill in values noted inside.

```shell
cp env.example .env
```

Make sure to copy your `Open_AI_API` key in this line:

```bash
LLM_TYPE=openai
OPENAI_API_KEY=sk-......
CHAT_MODEL=gpt-4o-mini
```

## Installing and connecting to Elasticsearch

There are a number of ways to install Elasticsearch. Cloud is best for most
use-cases. We also have [docker-compose-elastic.yml][docker-compose],
that starts Elasticsearch, Kibana, and Elastic Distribution of OpenTelemetry
(EDOT) Collector on your laptop in one step.

Once you decided your approach, edit your `.env` file accordingly.

For more information, visit our [Install Elasticsearch][install-es] tutorial.

Start a local development elasticsearch server using Docker:

```bash
docker run -p 127.0.0.1:9200:9200 -d --name elasticsearch \
  -e "discovery.type=single-node" \
  -e "xpack.security.enabled=false" \
  -e "xpack.license.self_generated.type=trial" \
  -v "elasticsearch-data:/usr/share/elasticsearch/data" \
  docker.elastic.co/elasticsearch/elasticsearch:8.15.0
```

## Connecting to LLM

We support several LLM providers, but only one is used at runtime, and selected
by the `LLM_TYPE` entry in your `.env` file. Edit that file to choose an LLM,
and configure its templated connection settings:

- azure: [Azure OpenAI Service](https://learn.microsoft.com/en-us/azure/ai-services/openai/)
- bedrock: [Amazon Bedrock](https://docs.aws.amazon.com/bedrock/)
- openai: [OpenAI Platform](https://platform.openai.com/docs/overview) and
  services compatible with its API.
- vertex: [Google Vertex AI](https://cloud.google.com/vertex-ai/docs)
- mistral: [Mistral AI](https://docs.mistral.ai/)
- cohere: [Cohere](https://docs.cohere.com/)

## Running the App

This application contains two services:

- create-index: Ingests data into elasticsearch
- api-frontend: Hosts the chatbot-rag-app application on http://localhost:3000

There are two ways to run the app: via Docker or locally. Docker is advised for
ease while locally is advised if you are making changes to the application.

### Run App Locally

Upload the knowledge base in the `data/documents` folder. You can upload any `.pdf` type files to expand your chatbot's knowledge base.

Create the index of your documents.

```bash
flask create-index
```

Run flask backend

```bash
flask run --port=3001
```

Leave the backend terminal open and run the frontend using yarn

navigate to `frontend`

```bash
cd frontend
```

install front-end packages

```bash
yarn
```

Run the chat-bot app with this command with chatbot hosted on the default port typicall: http://localhost;3000

```bash
yarn start
```

#### If you didn't have `yarn` installed, you can install it with `npm` install below.

The web assets are in the [frontend](frontend) directory, and built with yarn. If yarn is not installed, installed yarn with npm package manager.

```bash
npm install --global yarn
yarn --version
```

#### If you didn't have `npm` installed, you can follow the node.js installation guide below to install `node.js` and `npm` on your system:

[https://nodejs.org/en/download](https://nodejs.org/en/download)
