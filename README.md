# Monitor de capacete

> Apoio à prevenção. Não substitui a equipe de segurança.

Prova de conceito que conta, em um vídeo, quem está com e sem capacete e sugere ações coletivas de prevenção.

## Como testar no app

1. Envie um vídeo seu ou clique em **Carregar exemplo**.
2. Escolha o trecho (até 20 segundos) e, se quiser, edite as zonas.
3. Clique em **Analisar**. A IA roda na hora.
4. Opcional: digite a sua contagem para ver os erros do sistema.

Use só vídeos que você tem autorização para usar. Recortes da cabeça, sem desfoque, são enviados à API da Anthropic.

## Como funciona

1. O YOLO nano localiza e segue as pessoas.
2. O Claude Haiku avalia até 3 recortes da cabeça por pessoa.
3. O código decide: 2 respostas iguais em 3; senão, "verificar".
4. O Claude Haiku recebe só os números e sugere ações coletivas.

## Limites

- Pessoas distantes ou encobertas podem não ser contadas: em uma cena de obra, o sistema achou 6 de 8.
- Quem sai e volta conta de novo.
- Foram testados só 4 vídeos curtos, com uma contagem de referência não conferida por outra pessoa.
- O desfoque pode falhar em alguém muito distante. Confira as imagens antes de compartilhar.
- O app público limita as análises por sessão e por dia para controlar o custo.

## Rodar no seu computador

```
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python -m streamlit run streamlit_app.py
```

No Linux e no macOS, use `.venv/bin/python`. Copie `.env.example` para `.env` e preencha a sua chave.
Na nuvem, informe `ANTHROPIC_API_KEY` nos *secrets* do Streamlit. A chave nunca deve entrar no repositório.

## Dados e licenças

- Os exemplos são vídeos públicos e encenados da [Intel, sample-videos](https://github.com/intel-iot-devkit/sample-videos),
  CC BY 4.0. A pasta `exemplo/` tem quadros deles com anotações e desfoque.
- Os vídeos não ficam neste repositório: o app baixa o exemplo na hora.
- `gabarito_rascunho.csv` é a contagem de referência usada nos testes locais.
- O projeto usa [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), licença AGPL-3.0.
