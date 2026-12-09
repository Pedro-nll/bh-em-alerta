# BH em Alerta

Sistema acadêmico para consultar a concentração histórica estimada de sinistros de trânsito com vítimas nas nove regionais de Belo Horizonte. Trabalho de Tópicos em Computação I, PUC Minas - Coração Eucarístico. Equipe: Leandro Pacheco, Lucas Maia Rocha e Pedro Lambert.

## Uso

Sistema publicado: https://pedro-nll.github.io/bh-em-alerta/

Repositório: https://github.com/Pedro-nll/bh-em-alerta

Abra a URL publicada indicada em `reports/publicacao.json`. Escolha regional, mês, dia e faixa de horário e clique em **Consultar estimativa**. Leia a média estimada, a faixa de atenção, a explicação e as limitações. O ranking compara as regionais com os mesmos filtros. O quadro semanal mantém regional e mês. **Copiar link desta consulta** gera uma URL contendo apenas os quatro filtros.

O número é a média de sinistros por ocorrência daquele dia da semana no mês e horário, para a regional. Não representa risco individual, causalidade, total mensal ou recomendação de rota. Horários têm durações diferentes. Após carregar todos os artefatos, o cálculo funciona sem novas requisições; reabrir a página sem internet não é garantido.

## Executar localmente

Recomendado: Python 3.12 e Node.js 20. O site não precisa de Node para uso final.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m http.server 8080 --directory web
```

Abra http://localhost:8080. Não abra `index.html` por `file://`: o navegador precisa carregar módulos e JSONs por HTTP/HTTPS. O código da aplicação não usa framework, cookies, geolocalização ou analytics. A hospedagem pode manter registros técnicos de acesso. Na verificação do GitHub Pages, as cinco respostas não enviaram Set-Cookie; isso não certifica ausência em todas as situações.

## Fonte e obtenção dos dados

Conjunto oficial: [Ocorrência Sinistro Trânsito com Vítima](https://dados.pbh.gov.br/dataset/ocorrencia-sinistro-transito-com-vitima), Prefeitura de Belo Horizonte/Prodabel/BHTrans. Licença indicada no catálogo: Creative Commons Atribuição (CC BY). Não se atribui uma versão de licença que o catálogo não especifica.

Snapshot utilizado: `20261103_sinistro_transito_vitima.csv`, obtido em 08/12/2026. [Página do recurso](https://dados.pbh.gov.br/dataset/ocorrencia-sinistro-transito-com-vitima/resource/ab0ace16-4f14-4c42-9760-11bc461248c8). [Download oficial](https://ckan.pbh.gov.br/dataset/2bcb9166-649a-4abe-854d-b4ff87af6fb8/resource/ab0ace16-4f14-4c42-9760-11bc461248c8/download/20261103_sinistro_transito_vitima.csv). Se o download automatizado retornar 403, use o botão **Baixar** no portal. Salve em `data/raw/` com o nome original.

SHA-256: `961613a85d4f849fe6a2027ac8f7b363355e276b636f9e8f21a4b3b5987aa194`.

O CSV bruto fica fora do Git. A pasta local fornecida contém a cópia baixada para reprodução; o site distribui somente árvores, metadados e estatísticas agregadas, sem boletins ou coordenadas individuais. O snapshot reúne dados de janeiro/2016 a agosto/2026. A data no nome do arquivo é a publicação, não o fim do período de ocorrências.

## Reproduzir treinamento e testes

```bash
python src/pipeline.py --through 2026-08 --version 1.0.0
python -m pytest --junitxml=reports/pytest.xml
node tests/engine.test.js
```

Para medir a cobertura de todo o fluxo (incluindo treino real), execute:

```bash
python -m coverage run --source=src src/pipeline.py --through 2026-08
python -m pytest --cov=src --cov-append --cov-report=term-missing --cov-report=json:reports/coverage.json
```

A cobertura unitária isolada é menor: o arquivo reúne funções de limpeza e a orquestração de treinamento. O percentual consolidado inclui a execução integral de treinamento, não apenas os testes unitários.

A preparação normaliza as regionais, descarta categorias fora das nove oficiais e datas/horas/IDs inválidos, remove duplicatas por ID e cria a grade mensal completa com zeros. O alvo é contagem dividida pelo número de ocorrências do dia da semana no mês. Um mês totalmente ausente bloqueia o processamento. A cobertura de calendário não prova completude administrativa da fonte.

As faixas e os candidatos de hiperparâmetros ficam em `config/model.json`. O exportador e a interface usam os mesmos limites. O campo temporal da fonte é `DATA_HORA_BOLETIM`; o horário do boletim pode diferir do momento do sinistro.

Treino: 2016-01 a 2025-08 (43.848 linhas agregadas). Teste: 2025-09 a 2026-08 (4.536 linhas). Três blocos anuais de validação dentro do treino escolhem entre `min_samples_leaf` 4 e 16; ambos usam 80 árvores, profundidade máxima 14 e semente 42. Atributos categóricos usam one-hot fixo, com 34 colunas. O ano define a ordem temporal e não é entrada do modelo.

Random Forest: MAE 0,302455; RMSE 0,401887; acerto de faixas 58,8624%. Média histórica: MAE 0,314701; RMSE 0,418782; acerto 56,7019%. A escolha entre os dois preditores usa o teste final, como definido no planejamento, e pode tornar a métrica do vencedor otimista. Não se alterou a janela de teste nem os hiperparâmetros após essa comparação. O modelo avaliado é preservado sem refit no teste. Cortes de faixa: 0,25 e 0,75, calculados só no treino, com fronteiras inclusivas na faixa inferior.

## Arquitetura e arquivos

- `src/pipeline.py`: importação, limpeza, agregação, validação temporal, treino, avaliação e exportação.
- `web/engine.js`: validação do contrato, predição pelas árvores, faixas, explicação, ranking e URLs.
- `web/app.js`, `index.html`, `style.css`: interface estática responsiva e apresentação dos metadados.
- `web/assets/`: modelo JSON, métricas, ficha técnica, limitações e estatísticas agregadas.
- `data/processed/`: tabelas agregadas de treino e teste, sem eventos individuais.
- `tests/`: fixtures gerados no próprio teste e verificações Python/JavaScript.
- `reports/`: evidências de execução, qualidade, métricas e publicação.

A explicação local troca uma dimensão por vez por uma referência fixa: Centro-Sul, janeiro, segunda-feira, 10h-14h. Os dois maiores deltas absolutos aparecem no texto, com desempate pela ordem regional/mês/dia/faixa. Essa explicação é descritiva. A importância global é calculada permutando cada dimensão categórica original no teste.

## Atualização e publicação

O comando de treino sobrescreve os artefatos locais. Execute atualizações em uma cópia/branch, confira o período e os hashes, compare versões no MESMO conjunto de avaliação e peça revisão de outro integrante antes de publicar. Ainda não há gate automatizado de degradação de 5%, configuração de versão ativa ou rollback por arquivo único. É possível restaurar uma versão pelo histórico Git; isso não satisfaz integralmente o RNF19 original.

A entrega usa GitHub Pages com arquivos estáticos de `web/`, sem backend ou API de inferência. A origem em **Settings > Pages** está configurada como **GitHub Actions**. Para republicar, execute o workflow manual `pages.yml` sobre `main`. A [publicação inicial no Pages](https://github.com/Pedro-nll/bh-em-alerta/actions/runs/48213013040) foi aprovada. O workflow `ci.yml` foi executado e aprovado no GitHub Actions: [execução 3](https://github.com/Pedro-nll/bh-em-alerta/actions/runs/48212794894). Foram 31 testes Python aprovados, um teste da base bruta ignorado porque o CSV não integra o Git, e nove grupos JavaScript aprovados. Ruff e ESLint também passaram.

Não há credenciais, segredos ou tokens no código. Os arquivos `.openai/hosting.json` e `dist/`, quando presentes, pertencem à publicação pelo Sites; não são necessários para o GitHub Pages.

## Pendências de validação humana

Os resultados executados constam em `reports/`. Testes com cinco pessoas externas, leitor NVDA, Android físico, matriz completa de navegadores, zoom de 200%, latência de 50 consultas na interface e revisão por outro integrante continuam pendentes até que tenham evidência. Os 62 casos do plano anterior não são declarados automaticamente aprovados. O PDF distingue execução, cobertura parcial e pendência.

O sistema e este material foram implementados com assistência de IA nesta sessão. A equipe deve revisar o código e o relatório, compreender o pipeline e registrar a revisão antes da submissão acadêmica.

Os relatórios públicos pytest.log e pytest.xml têm caminhos locais e identificação do computador removidos; os resultados dos testes foram preservados. Caches de ferramentas não fazem parte do repositório.

## Verificação ampliada e entrega

Foram verificadas seis larguras de tela, nove regionais, navegação por teclado, recuperação após falha de carregamento e continuidade de consultas após indisponibilidade do servidor. Em ensaio adicional, 50 consultas pelos quatro filtros passaram: título da regional, nove itens no ranking, 42 células rotuladas e ausência de NaN/undefined; sem erros de console observados. Esse ensaio foi funcional e não mediu latência. Antes da migração, três auditorias móveis PageSpeed/Lighthouse na hospedagem anterior obtiveram 100 em Performance, 100 em Acessibilidade, 100 em Boas Práticas e 92 em SEO. São ensaios de laboratório; não substituem testes com aparelhos e pessoas. Evidências: `reports/verificacao_ampliada.json`, `reports/verificacao_http.json` e `reports/lighthouse.json`.

O relatório final e o guia interno estão em `docs/`. A entrega solicitada é o relatório PDF e a URL pública do sistema, acompanhada de instruções de uso. O guia e o roteiro editável orientam as verificações humanas ainda pendentes.

A migração foi verificada em `reports/migracao_github_pages.json`: HTTPS, quatro JSONs, modelo idêntico ao local, 50 consultas funcionais e restauração de filtros pela URL. Não houve nova medição de Lighthouse ou latência no Pages.
