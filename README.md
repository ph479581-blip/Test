# H3 Studio

Interface independente, calma e sem nós para geração de imagens e vídeos com **MiniMax-H3** (sem ComfyUI).

## Estrutura do repositório

- `src/`, `index.html`, `server.ts`: interface web React + servidor de desenvolvimento/ponte em Node.
- `python/server.py`, `python/engine.py`, `python/requirements.txt`: motor Python puro (`diffusers` + `ModularPipeline`) que também serve a interface compilada em `dist/`.
- `notebooks/H3_Studio_Kaggle_Colab.ipynb`: notebook pronto para clonar este repositório no **Kaggle** ou **Google Colab** com GPU.

## Como rodar no Kaggle (com GPU)

1. Suba este projeto para um repositório no GitHub.
2. Importe `notebooks/H3_Studio_Kaggle_Colab.ipynb` no Kaggle.
3. Ative **Internet: ON** e selecione a GPU em **Accelerator** (se usar repositório com licença restrita, adicione `HF_TOKEN` em **Add-ons → Secrets**).
4. Na Célula 1, preencha `GITHUB_REPO` com a URL do seu repositório e execute as células em ordem.
5. Abra o link `trycloudflare.com/?token=...` exibido na última célula.

## Como rodar localmente

### Modo interface + demonstração (Node + FFmpeg)
```bash
npm install
npm run dev
```
Acesse `http://127.0.0.1:3000`.

### Modo GPU local (Python)
```bash
npm install && npm run build
pip install -r python/requirements.txt
python python/server.py
```
Acesse `http://127.0.0.1:7860`.
