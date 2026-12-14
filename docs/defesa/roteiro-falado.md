# Roteiro falado da defesa: "Do Empate à Destilação"

Roteiro para acompanhar o filme parada a parada. Cada parada traz quatro partes:

- **[Tela]**: o que está projetado.
- **[Fala]**: o que dizer, em primeira pessoa.
- **[Se perguntarem]**: respostas prontas, com a âncora na dissertação (numeração do PDF).
- **[Cuidado]**: o que não dizer, e o que dizer no lugar.

Paradas marcadas **P** formam o caminho principal (setas → e ←, ou espaço, no filme). As marcadas **R** são reserva (↓ e ↑): abra-as só se a banca puxar o assunto. O caminho principal soma cerca de 49 minutos a 130 palavras por minuto.

Os rótulos dizem a origem de cada afirmação: "contexto da literatura" (não é resultado desta dissertação), "inferência" (leitura do autor, não medida), "recálculo" (conta sobre artefatos versionados, fora do texto) e "relatório estendido" (está só na versão longa).

## Índice

| Cena | Tempo do caminho principal |
|---|---|
| Cena 0: Título | 1,5 min |
| Cena 1: O mundo tabular e as perguntas | 3,8 min |
| Cena 2: As máquinas | 3,0 min |
| Cena 3: Comparar sem se enganar | 3,9 min |
| Cena 4: O empate | 3,8 min |
| Cena 5: A virada, aprender sem treinar | 4,0 min |
| Cena 6: Os números da virada | 3,3 min |
| Cena 7: O preço | 2,5 min |
| Cena 8: Decidir | 5,0 min |
| Cena 9: A recuperação: destilação | 8,0 min |
| Cena 10: No tamanho certo | 2,1 min |
| Cena 11: O quadro de hipóteses | 1,5 min |
| Cena 12: O que não se pode afirmar | 2,0 min |
| Cena 13: As perguntas difíceis | 0,5 min |
| Cena 14: Conselho ao praticante | 1,7 min |
| Cena 15: Encerramento | 2,5 min |

Anexos no fim: glossário falado e "Se a banca perguntar sobre campos vizinhos".

# Cena 0: Título

> Tempo do caminho principal: 1,5 min · 3 paradas principais · 1 de reserva
> Ideia da cena em uma frase: a dissertação testa, com 250 medições sob um protocolo só, se a máxima "em tabelas, gradient boosting sempre vence" ainda vale em 2026.
> De onde venho e para onde vou: é a abertura da defesa; daqui sigo para a cena 1, que explica por que tabelas são um problema difícil e quais são as perguntas do trabalho.

## c0 · c0-a · P
### [Tela]
Só a frase entre aspas "Em dados tabulares, gradient boosting sempre vence." e, abaixo dela, a pergunta "Ainda é verdade?". Nenhum número.
### [Fala]
Começo por uma frase que se ouve há mais de dez anos: em tabelas, gradient boosting sempre vence. Tabela é a planilha comum, com linhas e colunas. Gradient boosting é um comitê de árvores de decisão em que cada árvore nova corrige os erros das anteriores. A minha dissertação pergunta se a frase ainda vale em 2026. A próxima tela mostra o tamanho da medição.
### [Cuidado]
- Não diga "o gradient boosting perdeu" nem "os foundation models venceram as árvores". Diga "a dissertação testa se a máxima ainda vale; a resposta é um empate no núcleo de 11 modelos e, com a geração de 2026, um líder que os testes não separam".
- Não diga "a dissertação mostra por que as árvores vencem". Diga "a explicação é a usual da literatura; o meu trabalho mede se a vantagem ainda existe".

## c0 · c0-b · L1 · P
### [Tela]
A grade de quadradinhos com o texto "250 de 252 células (1 célula = 1 modelo × 1 dataset; 14 × 18 = 252) · duas exclusões estruturais [2.1]". A legenda diz que são 14 modelos em 18 datasets e que o helena, de 100 classes, fica fora dos dois foundation models.
### [Fala]
Esta grade é o trabalho inteiro. Cada quadradinho é uma célula: um modelo treinado, ajustado e medido num dataset, uma tabela pública. São 14 modelos e 18 datasets: 252 células. Eu medi 250. Faltam duas: o helena, de 100 classes, nos dois foundation models, modelos pré-treinados que preveem sem treinar na tabela nova. Nas versões que usei, eles aceitam no máximo 10 classes: é limite do modelo, não falha de execução. Agora, o título.
### [Se perguntarem]
- **(G01)** O que são essas células, e por que são 250 e não 252? **R:** Cada célula é um par modelo e dataset: um modelo treinado, ajustado e medido numa tabela pública do OpenML. São 14 modelos e 18 tabelas, então 252 células possíveis, e eu medi 250. As duas ausentes são o TabPFN e o TabFM no helena, que tem 100 classes. Eu não preenchi essas duas com valor nenhum: imputar o pior posto puniria um limite conhecido, e imputar a média fabricaria dado. Na figura de calor da dissertação, a cor é o posto do modelo dentro de cada linha, então a comparação válida é dentro do dataset, nunca entre datasets. *Âncora: cap. 4, abertura e seção 4.1; cap. 3, seções 3.3 e 3.7; Apêndice A.*
- **(G02)** Por que os dois foundation models não rodam no helena? Não existe adaptação para muitas classes? **R:** O TabPFN, na versão 2.5, e o TabFM, na versão 1.0.1, foram pré-treinados com problemas de até 10 classes, e as bibliotecas recusam mais do que isso. A dissertação chama isso de exclusão estrutural: é limite nativo, não erro de execução, e também não é impossibilidade. Para o TabPFN existe uma extensão oficial, o ManyClassClassifier, que decompõe o problema em subproblemas menores. Eu não a usei porque o que está sob teste é o modelo na forma nativa, sem camadas de extensão; o resultado com a extensão não foi medido. Para o TabFM, a dissertação não discute uma extensão equivalente. *Âncora: cap. 3, seções 3.3 e 3.9; cap. 2, seção 2.2. O limite de 10 do TabPFN-2.5 vem da biblioteca fixada; a dissertação escreve o número só para o TabFM.*
- **(G-C1)** É correto dizer que esses modelos têm uma saída de tamanho fixo e que a arquitetura não comporta 100 classes? **R:** Está perto, mas eu digo de outro jeito. O limite vem do pré-treino: as tabelas sintéticas usadas para treinar as duas versões tinham no máximo 10 classes, e as camadas que leem e escrevem o rótulo têm 10 posições. Então, na forma nativa, o modelo não aceita 100 classes e a biblioteca devolve erro. Não é uma impossibilidade da arquitetura em geral. A formulação segura é "limite nativo das versões usadas, herdado do pré-treino". *Âncora: cap. 2, seção 2.2; cap. 3, seções 3.3 e 3.9. O detalhe das camadas é leitura do código das bibliotecas, não texto da dissertação.*
- **(N01)** Por que manter o helena no benchmark, se dois modelos não rodam nele? Não seria mais limpo tirar? **R:** Eu preferi manter, por método. Tirar o helena deixaria a grade completa, mas esconderia o tipo de restrição que um estudo de decisão prática deve mostrar: há problemas reais com muitas classes, e ali os dois foundation models, na forma nativa, não são opção. A célula vazia é informação sobre o modelo. O preço é declarado: os postos de multiclasse dos foundation models são médias sobre dois datasets, e as análises que precisam de matriz completa usam só os modelos com cobertura total ou excluem o helena. *Âncora: cap. 4, abertura; cap. 3, seções 3.7 e 3.9.*
- **(G03)** [remissão] Mais adiante você explica como cada modelo funciona e por que o helena ficou de fora? **R:** Sim, em dois lugares. Na cena 2 eu explico as três famílias de modelos. Na cena 5 eu explico o aprendizado em contexto, e é ali que o limite de classes volta, como herança do pré-treino. A regra prática reaparece no fluxograma da cena 8: mais de 10 classes exclui os foundation models. *Âncora: cap. 2, seção 2.2; cap. 5, seção 5.5.*
### [Cuidado]
- Não diga "a arquitetura não comporta 100 classes" nem "foundation models não conseguem muitas classes". Diga "limite nativo das versões usadas, herdado do pré-treino; existe extensão oficial do TabPFN, que eu não medi".
- Não diga "todos os modelos rodaram em tudo". Diga "250 de 252, com duas exclusões estruturais declaradas e nunca imputadas".
- Não cite limites de classes de versões mais novas, fora do elenco: esse número não foi conferido na fonte primária.

## c0 · c0-b · L2 · R
### [Fala]
Mesma tela; sigo.

## c0 · c0-c · P
### [Tela]
A capa formal: o título em inglês, "Models for Tabular Data in the Era of Foundation Models: a Multi-Criteria Benchmark, an Evaluated Decision Framework, and Distributional Distillation", o nome do autor, a orientação de Germano Crispim Vasconcelos, CIn-UFPE, e a linha "14 modelos · 18 datasets · um protocolo só". A legenda resume os três estudos e lista as teclas de navegação.
### [Fala]
O título tem três partes, três estudos. Um benchmark multicritério: comparo acerto e custo. Um arcabouço de decisão: o que esses números permitem dizer a quem escolhe um modelo. E a destilação distribucional: ensinar um modelo rápido a imitar um caro. Os três usam o mesmo protocolo. Antes, explico por que tabelas são um problema difícil.
### [Se perguntarem]
- **(G21)** Benchmark multicritério é o treino e a inferência que você rodou? O que quer dizer multicritério, e o que é complementaridade por instância? **R:** Multicritério quer dizer que cada modelo recebe mais de uma nota. Além do acerto, medi três custos nas mesmas condições: o tempo de treino, o tempo de ajuste de hiperparâmetros e a latência, que é o tempo para prever uma linha. Na matriz de decisão entram ainda a robustez e a interpretabilidade, esta última como juízo qualitativo, não como medida. Complementaridade por instância é outra análise: comparo linha a linha do teste onde um foundation model e o XGBoost concordam e quem acerta quando discordam. A concordância mediana é de 0,950 com o TabPFN e de 0,936 com o TabFM, então a disputa fica numa franja pequena. *Âncora: cap. 1, seção 1.4; cap. 3, seção 3.8; cap. 5, seção 5.1; cap. 4, seção 4.5.*
### [Cuidado]
- O título diz "Evaluated Decision Framework". Não diga "fluxograma avaliado" nem "roteador validado". Diga "avaliados foram o roteador aprendido, que falha fora da amostra, as políticas fixas, de forma descritiva, e a análise de acurácia contra latência; o fluxograma é uma síntese desses estudos".
- Não diga "destilei o conhecimento do modelo caro". Diga "o aluno retém uma parte pequena e medida da forma da distribuição prevista pelo professor", e deixe o número para a cena 9.

---

# Cena 1: O mundo tabular e as perguntas

> Tempo do caminho principal: 3,8 min · 8 paradas principais · 5 de reserva
> Ideia da cena em uma frase: tabelas não têm a estrutura que deu vantagem às redes em imagem e texto, a literatura discorda sobre quem vence, e disso saem três perguntas de pesquisa e cinco contribuições.
> De onde venho e para onde vou: venho da capa, que deu a escala do trabalho (250 células); saio para a cena 2, que explica o que cada família de modelos calcula.

## c1 · c1-cap · P
### [Tela]
Cartela de abertura: "CENA 1 · O mundo tabular · Por que tabelas são difíceis para arquiteturas espertas?". Sem legenda e sem números.
### [Fala]
Em imagem e em texto, as redes neurais venceram porque o desenho delas explora a estrutura do dado. Arquitetura é isto: o desenho da rede, com uma suposição sobre o dado embutida. A pergunta desta cena é por que isso não rendeu o mesmo em tabelas. Começo por uma foto.
## c1 · c1-tudo · L1 · P
### [Tela]
Três painéis lado a lado: uma imagem, uma frase e uma tabela pequena (colunas idade, renda, plano e alvo, com três linhas). Nesta parada o destaque é a imagem. Legenda: "Embaralhe os pixels de uma imagem e o gato some: a convolução explora a vizinhança entre pixels."
### [Fala]
Pegue a foto de um gato e embaralhe os pixels, os pontinhos da imagem. O gato some. A informação estava na vizinhança: um pixel só faz sentido ao lado dos vizinhos. A rede convolucional, feita para imagens, olha justamente para grupos de pixels vizinhos. Agora, uma frase.
## c1 · c1-tudo · L2 · P
### [Tela]
Os mesmos três painéis, agora com o destaque na frase. Legenda: "Embaralhe as palavras de uma frase e ela se desfaz: a ordem carrega o sentido."
### [Fala]
Num exemplo inventado: "o cachorro mordeu o menino". Se eu embaralho as palavras, posso ler "o menino mordeu o cachorro", ou nada com sentido. No texto, a informação está na ordem, e os modelos de linguagem foram desenhados para levar a ordem em conta. Falta a tabela.
## c1 · c1-tudo · L3 · P
### [Tela]
Os mesmos painéis, com o destaque na tabela: colunas idade, renda, plano e alvo; linhas "34 · 2,1 · B · sim", "51 · 5,7 · A · não" e "22 · 1,3 · B · sim". Legenda: "Embaralhe as colunas de uma tabela: nada muda. Colunas heterogêneas, sem ordem nem vizinhança."
### [Fala]
Na tabela: idade, renda, plano e a resposta. Se eu troco as colunas de lugar, o problema é o mesmo. Não há vizinhança nem ordem entre colunas, e elas são heterogêneas: anos, renda, uma categoria. Isto é uma propriedade dos dados, não um argumento a favor de um modelo: a arquitetura não encontra estrutura pronta para explorar. A consequência vem a seguir.
### [Se perguntarem]
- **(G-C4)** Uma MLP, a rede densa comum, também não depende da ordem das colunas. Então o que o "embaralhar colunas" prova a favor das árvores? **R:** Sozinho, não prova nada a favor das árvores, e eu não quero que a animação seja lida assim. Embaralhar colunas é uma propriedade dos dados: mostra que as arquiteturas especializadas perdem, em tabelas, a vantagem que tinham em imagem e texto. A dissertação não discute essa objeção; a minha leitura é que o argumento tem dois passos. O segundo passo, por que as árvores ficam à frente, vem de Grinsztajn e coautores, de 2022: redes tendem a soluções suaves, sofrem mais com colunas inúteis e tratam qualquer mistura de colunas como equivalente, quando numa tabela cada coluna tem significado próprio. Isso é contexto da literatura, não resultado meu. *Âncora: cap. 2, seção 2.1 ("the usual explanation"); contexto: Grinsztajn, Oyallon e Varoquaux (NeurIPS 2022), seção 5.*
### [Cuidado]
- Não diga "as árvores vencem porque embaralhar colunas não muda nada". Diga "embaralhar colunas tira o trunfo das arquiteturas especializadas; por que as árvores ficaram à frente é a explicação usual da literatura".

## c1 · c1-tudo · L4 · R
### [Tela]
Os mesmos painéis. Legenda nova: "Sem estrutura para uma arquitetura explorar de graça, as arquiteturas especializadas perdem o trunfo. Por que as árvores ficam à frente é a explicação usual, na próxima tela."
### [Fala]
Sem vizinhança e sem ordem para explorar, as arquiteturas especializadas perdem o trunfo que tinham em imagem e em texto. Reparem no que eu não disse: eu não disse que, por isso, as árvores vencem. Uma rede densa comum também não liga para a ordem das colunas. O motivo de as árvores terem ficado à frente é outro. É a explicação usual da literatura, e ela vem na tela seguinte.
### [Cuidado]
- Não diga "a vantagem fica com quem corta uma coluna por vez" como conclusão do embaralhamento. Diga "as arquiteturas especializadas perdem o trunfo; a explicação da vantagem das árvores vem da literatura".

## c1 · c1-fecho · P
### [Tela]
Texto de fecho: "Sem estrutura de graça, o estado da arte foi, por mais de uma década, de comitês de árvores. O que fica desta cena: embaralhar colunas não muda o problema [1.1]". Legenda: "É a explicação usual para o domínio dos comitês de árvores, a hipótese nula contra a qual toda proposta nova se mede."
### [Fala]
Por mais de uma década, o melhor em tabelas foi dos comitês de árvores. Uma árvore de decisão prevê com perguntas simples, uma coluna e um limiar por vez, como "renda maior que três mil?". Esta é a explicação usual da literatura, e eu não a demonstro. Na dissertação, as árvores são a hipótese nula: o padrão que toda proposta nova precisa superar. A literatura discorda sobre se alguém já superou.
### [Se perguntarem]
- **(N02)** A sua dissertação demonstra por que as árvores vão bem em tabelas, ou só repete a explicação da literatura? **R:** Só registra a explicação da literatura, e o texto é cuidadoso: chama de "a explicação usual" e cita quem a propôs. O meu trabalho não testa mecanismos. Ele mede outra coisa: se a vantagem prática das árvores ainda existe em 2026, sob um protocolo único, com o custo junto. A resposta medida é que, no núcleo de 11 modelos, o topo da classificação binária é um empate estatístico, e que, com a geração de 2026, aparece um líder que não é uma árvore, sem separação confirmada pelos testes. *Âncora: cap. 2, seções 2.1 e 2.2; cap. 4, seções 4.1 e 4.4.*
- **(G04, G05, G06, G07, G08, G09)** [remissão] Como funcionam essas árvores, como são treinadas, como escolhem os cortes? Dá um exemplo simples? **R:** Em uma frase: a árvore faz perguntas simples, uma coluna e um limiar por vez, e o gradient boosting soma centenas de árvores pequenas, cada uma corrigindo o que as anteriores ainda erram. Como a árvore é construída, como ela mede um bom corte e um exemplo com números eu mostro na cena 2, que é a das máquinas. Peço para guardar a pergunta até lá. *Âncora: cap. 2, seção 2.2; o detalhe da construção está no relatório estendido.*
### [Cuidado]
- Não diga "as árvores vencem em tabelas" como fato de hoje. Diga "foi o estado da arte por mais de uma década; se ainda é, é o que eu meço".
- Não diga "hipótese nula" como se fosse um teste estatístico formal aqui. Diga "o padrão contra o qual toda proposta nova se mede".

## c1 · c1-lit · P
### [Tela]
Título: "Duas narrativas na literatura: 'árvores vencem' e 'o deep learning moderno alcançou'". Linhas: "Grinsztajn et al. (2022): funções-alvo irregulares, atributos não informativos e dados não invariantes a rotação favorecem as árvores"; "McElfresh et al. (2023): em escala maior, redes vencem com frequência não trivial"; "Gorishniy et al. (2021): protocolos padronizados · RealMLP e TabM: o DL moderno alcança · TabArena: benchmark vivo"; "leitura desta dissertação: as duas narrativas são condicionais ao tamanho amostral e à tarefa [cap. 2, seção 2.7]". Legenda nova: as duas são condicionais ao tamanho amostral e à tarefa, sem um n crítico universal.
### [Fala]
A literatura conta duas histórias. Na primeira, árvores vencem: Grinsztajn e coautores, em 2022, apontam motivos, como regras com saltos e colunas que não ajudam a prever. Na segunda, o deep learning, as redes profundas, alcançou: McElfresh e coautores, em 2023, veem redes vencendo com frequência. A minha leitura: as duas são condicionais ao tamanho da amostra e à tarefa, sem um tamanho crítico universal. Daí saem três perguntas.
### [Se perguntarem]
- **(G10)** Quer dizer que desde 2023 nenhum modelo bateu as árvores? Qual é a linha do tempo? **R:** Bateu, e a ordem das datas ajuda; tenho uma tela de reserva com ela. Em 2021 Gorishniy e coautores padronizam o protocolo, em 2022 Grinsztajn mostra árvores à frente de redes treinadas do zero, em 2023 McElfresh vê redes vencendo com frequência, em 2024 e 2025 chegam RealMLP e TabM, em janeiro de 2025 sai o TabPFN v2 na Nature e em junho de 2026 o TabFM. No meu benchmark, sem o TabFM, o topo da classificação binária é um empate. Com ele, o TabFM tem o melhor posto médio nas três tarefas e é o melhor modelo em 13 dos 18 datasets, sem separação confirmada pelos testes. As datas são contexto da literatura; os resultados são meus. *Âncora: cap. 2, seção 2.7; cap. 4, seções 4.1 e 4.4.*
- **(apoio)** Quais modelos recentes sustentam a segunda narrativa? **R:** Modelos de 2024 e 2025, como RealMLP e TabM, encostam nas árvores; os dois estão no meu elenco e eu os explico na cena 2. Isso é contexto da literatura. *Âncora: cap. 2, seção 2.7.*
- **(G12)** O que são funções-alvo irregulares e atributos não informativos, e por que favorecem as árvores? **R:** A função-alvo é a regra que liga as colunas à resposta. Ela é irregular quando não é suave: tem degraus e saltos, como um desconto que começa exatamente acima de duzentos reais, num exemplo inventado. Atributo não informativo é uma coluna que não ajuda a prever, como um código interno sem relação com a resposta. A árvore lida bem com os dois: um degrau custa um único corte, e uma coluna inútil não é escolhida, porque não dá ganho. Isso é contexto da literatura, de Grinsztajn e coautores; a dissertação registra a atribuição e não a testa. *Âncora: cap. 2, seção 2.7; contexto: Grinsztajn et al. (2022), seção 5.*
- **(G17)** A árvore é boa porque sobreajusta, e a rede suaviza? **R:** Não é sobreajuste. Sobreajuste é ajustar ruído: decorar acidentes da amostra que não se repetem em dados novos. O que a árvore faz bem é outra coisa: ela representa funções constantes por partes, então um salto verdadeiro da regra custa um único corte, e capturá-lo é acertar, o que aparece no teste e não só no treino. Árvores também podem decorar ruído se forem fundas demais, e por isso o boosting usa árvores rasas, passo pequeno e parada antecipada. Todos os meus números vêm de um conjunto de teste que nenhuma etapa de seleção viu. *Âncora: cap. 2, seção 2.2; cap. 3, seção 3.4; contexto: Grinsztajn et al. (2022).*
- **(G-C6)** Então, com poucos dados os modelos novos ganham, e com muitos dados as árvores continuam fortes? **R:** Essa frase é mais simples do que os meus dados permitem. Nas curvas de aprendizado, as redes ultrapassam as árvores em 3 de 5 datasets, mas em pontos diferentes, e não existe um tamanho crítico universal. O TabPFN lidera com até 4.000 amostras, com posto médio 1,0 contra 2,8 do XGBoost, só que isso foi medido subamostrando cada dataset, e não confina a vantagem dos foundation models a dados pequenos. Na análise por instância, a hipótese de que a vantagem encolhe com o tamanho foi refutada pelo critério registrado: os dados não mostram a vantagem encolhendo com o tamanho, nem crescendo. *Âncora: cap. 2, seção 2.7; cap. 4, seções 4.3 e 4.5.*
- **(G-C7)** Quais são os dois foundation models da tese? O TabICL é um deles? **R:** Os dois que eu avalio são o TabPFN, na versão 2.5, da Prior Labs, e o TabFM, na versão 1.0.1, do Google Research. O TabICL não está no meu elenco: aparece só na revisão da literatura. O TabICLv2 e o TabPFN-3 são anteriores ao fechamento do elenco e não foram incluídos, o que está declarado como limitação. O TabPFN-3.5 saiu depois e ficou fora pela data. *Âncora: cap. 3, seções 3.3 e 3.9; cap. 2, seção 2.7; cap. 7, seção 7.4.*
### [Cuidado]
- Não diga "as duas narrativas valem em regimes distintos" nem "poucos dados, modelos novos; muitos dados, árvores". Diga "as duas são condicionais ao tamanho amostral e à tarefa, sem um n crítico universal".
- Não diga "a árvore overfita e a rede suaviza". Diga "a árvore representa funções constantes por partes; um salto real custa um corte".
- A tela lista três motivos de Grinsztajn e coautores. A dissertação cita os três (irregularidade, atributos não informativos e falta de invariância a rotação, cap. 2, seção 2.7). Os detalhes dos experimentos do artigo são contexto da literatura.
- Não diga "TabICL" quando quiser dizer TabFM. Os dois foundation models da tese são o TabPFN (v2.5) e o TabFM (v1.0.1).

## c1 · c1-r-cronologia · R · NOVA
### [Tela]
Título: "As duas narrativas numa linha do tempo". Cinco linhas: "2021 · Gorishniy et al.: protocolo padronizado para deep learning tabular"; "2022 · Grinsztajn et al.: árvores à frente de redes treinadas do zero"; "2023 · McElfresh et al.: em grade maior, redes vencem com frequência não trivial"; "2024 e 2025 · RealMLP e TabM alcançam; TabPFN v2 sai na Nature"; "2026 · TabFM (junho): os dois benchmarks de referência são anteriores a esta geração". Legenda: a controvérsia nasceu entre modelos treinados em cada tabela; os foundation models chegam depois e deslocam a pergunta para pré-treinado contra treinado do zero.
### [Fala]
Em ordem de data fica mais claro. Em 2021, Gorishniy e coautores padronizam o protocolo do deep learning tabular. Em 2022, Grinsztajn e coautores mostram árvores à frente de redes treinadas do zero. Em 2023, McElfresh e coautores, numa grade maior, veem redes vencendo com frequência não trivial. Em 2024 e 2025, RealMLP e TabM alcançam, e o TabPFN v2 sai na Nature. Em junho de 2026 chega o TabFM. Os dois benchmarks de referência são anteriores a essa geração. As datas são contexto da literatura. A pergunta deixa de ser árvore contra rede e passa a ser pré-treinado contra treinado do zero.
### [Se perguntarem]
- **(G11)** E o TabPFN e o TabFM? Onde os foundation models entram nessas duas narrativas? **R:** Em nenhuma das duas, e esse é o ponto. As duas narrativas discutem árvores contra redes treinadas do zero em cada tabela. Os foundation models são uma terceira via: um modelo pré-treinado que prevê sem ajustar pesos. A dissertação diz que a chegada deles desloca a controvérsia para pré-treinado contra treinado do zero, e que os dois benchmarks de referência são anteriores a essa segunda geração, o que é questão de data e não defeito. A lacuna que eu ataco é medir os dois, o TabPFN 2.5 e o TabFM, sob o mesmo protocolo dos outros doze modelos. *Âncora: cap. 2, seção 2.7; cap. 4, abertura e seção 4.4.*
- **(G13)** E os foundation models diante de funções-alvo irregulares? **R:** A dissertação não testa isso, e eu prefiro dizer assim. O que eu meço é o resultado: sob o mesmo protocolo, os dois foundation models ficam à frente no posto médio. Por que ficam, eu não sei dizer com os meus dados. O que existe é evidência dos proponentes: os autores do TabPFN relatam, em funções sintéticas de brinquedo, boa aproximação de uma função degrau e robustez a colunas não informativas. Isso é deles, fora do meu protocolo, e os achados de Grinsztajn valem para redes treinadas do zero e não se transferem automaticamente. *Âncora: cap. 2, seção 2.2; contexto: Hollmann et al. (Nature, 2025), lido por via indireta.*
- **(N04)** O regime de Grinsztajn e coautores é o mesmo do seu benchmark? Dá para comparar as conclusões? **R:** Não é o mesmo, e eu não comparo números. Eles usam 45 datasets e truncam o treino em 10.000 amostras, comparando árvores com redes treinadas do zero. Eu uso 18 datasets com teto de 100.000 amostras, 14 modelos e dois foundation models que não existiam na forma atual. O que eu herdo deles é a pergunta e uma parte do material: a minha variante do california_housing vem do benchmark deles, com o alvo binarizado na mediana, e isso está declarado em nota. As minhas conclusões valem para o meu regime, de dados pequenos a médios. *Âncora: cap. 3, seção 3.2; os números de Grinsztajn et al. (2022) são contexto da literatura.*
- **(N05)** McElfresh e coautores, em 2023, já diziam que o TabPFN era exceção. Então a virada dos foundation models não é notícia velha? **R:** Em parte a pista já estava lá. O resumo daquele artigo chama o TabPFN de exceção notável, mesmo limitado a cerca de 3.000 pontos de treino. Mas aquele era o TabPFN da primeira geração. O que eu meço é a segunda: o TabPFN 2.5, com contexto nativo de 50.000 linhas, e o TabFM, de outro laboratório, sob o mesmo protocolo dos outros doze modelos, com o custo medido. A novidade não é a ideia: é a comparação neutra dos dois e o preço. *Âncora: cap. 2, seções 2.2 e 2.7; contexto: resumo de McElfresh et al. (2023).*
### [Cuidado]
- Não diga "nada bateu as árvores desde 2023" nem "os foundation models venceram as árvores". Diga "há um líder consistente no posto médio, que os testes, de baixo poder, não separam".
- Diga "as datas são contexto da literatura"; os resultados medidos por mim começam na cena 4.

## c1 · c1-r-achados · R · NOVA
### [Tela]
Título: "Os três achados de Grinsztajn et al. (2022)". Linhas: "1 · Redes tendem a soluções suaves; alvos tabulares têm saltos e degraus"; "2 · Colunas não informativas atrapalham mais as redes do tipo MLP"; "3 · Os dados não são invariantes a rotação; a MLP é, a árvore não"; "Suavizar o alvo de treino piora as árvores e quase não muda as redes"; "a dissertação cita os três achados · experimentos do artigo: contexto da literatura". Legenda: embaralhar colunas não distingue MLP de árvore; o que favorece as árvores, segundo o artigo, são alvos irregulares, colunas inúteis e a base das colunas, que a árvore respeita.
### [Fala]
Isto é contexto da literatura, não resultado meu. O artigo tem três achados sobre redes treinadas do zero. Um: as redes tendem a soluções suaves, e as regras das tabelas têm saltos. Num exemplo inventado, quem tem 17 anos não tira carteira de motorista e quem tem 18 tira. É um degrau, e a árvore o resolve com um corte. Dois: colunas inúteis atrapalham mais as redes do tipo MLP, a rede densa comum. Três: os dados não são invariantes a rotação. A MLP trata qualquer mistura de colunas como equivalente, e a árvore corta uma coluna por vez. A minha dissertação cita os três.
### [Se perguntarem]
- **(G14)** Não entendi o que são funções-alvo irregulares. **R:** Pense na regra que o mundo usa para gerar a resposta. Se eu mudo um pouco a entrada e a resposta muda um pouco, a regra é suave, como o preço de um imóvel que sobe aos poucos com a área. Se eu mudo um pouco a entrada e a resposta pula, a regra é irregular: com 17 anos e 11 meses não se tira carteira, com 18 se tira. Tabelas reais têm muitas regras assim, como faixas de imposto e limites de contrato. Os dois exemplos são ilustrações minhas; irregular não quer dizer ruidoso nem importante. *Âncora: cap. 2, seção 2.7; contexto: Grinsztajn et al. (2022), seção 5.*
- **(G15)** "Atributo muito informativo" é a mesma coisa que "função irregular"? **R:** Não, são duas perguntas diferentes sobre uma coluna. Informativo responde a "quanto": quanto a resposta depende daquela coluna. Irregular responde a "como": se a resposta muda aos poucos ou aos saltos. Num exemplo inventado, a área de um imóvel é muito informativa e suave, e a idade em relação aos 18 anos é muito informativa e irregular. O artigo trata os dois como achados separados, com experimentos separados: num os autores suavizam a resposta, no outro retiram ou acrescentam colunas inúteis. *Âncora: cap. 2, seção 2.7; contexto: Grinsztajn et al. (2022), seção 5.*
- **(G16)** Qual é a definição do artigo, com certeza, e que experimento a sustenta? **R:** O artigo não dá uma definição matemática; ele define pelo experimento. Os autores suavizam a resposta nos dados de treino, isto é, trocam cada valor por uma média ponderada dos vizinhos. Se a regra verdadeira fosse suave, isso não mudaria nada. O que acontece é que as árvores pioram bastante e as redes quase não mudam, e a conclusão deles é que as irregularidades eram reais e as árvores as estavam aprendendo. O título do achado é "redes neurais são enviesadas para soluções suaves demais"; a minha dissertação não mediu irregularidade nos seus 18 datasets. *Âncora: cap. 2, seção 2.7; contexto: Grinsztajn et al. (2022), seção 5.1, conferido na página do arXiv, não no PDF.*
- **(G-C5)** O artigo tem dois achados ou três? Qual é o terceiro e por que importa? **R:** São três. O terceiro diz que os dados tabulares não são invariantes a rotação, e que o método de aprendizado também não deveria ser. Uma MLP trata qualquer mistura das colunas como equivalente, e numa tabela cada coluna tem significado próprio. Os autores giram os dados ao acaso, as árvores pioram e a ordem dos modelos se inverte. A minha dissertação cita os três, e o terceiro é o que melhor sustenta o argumento de que cada coluna tem significado próprio. *Âncora: cap. 2, seções 2.1 e 2.7; contexto: Grinsztajn et al. (2022), seção 5.*
- **(N03)** O Transformer tabular também sofre do problema da rotação? Então por que os modelos de atenção não ganham no seu benchmark? **R:** Segundo o próprio artigo, não: o achado da rotação e o das colunas inúteis valem para redes do tipo MLP e ResNet, e o FT-Transformer, que cria uma representação para cada coluna, aparece do lado menos afetado. Ou seja, os três achados explicam uma parte da desvantagem das redes, não tudo. No meu benchmark, os modelos de atenção ficam no grupo empatado do topo da classificação binária, sem vantagem, e eu não tenho um experimento que diga por quê. A dissertação mede resultado sob protocolo uniforme e não discute essa ligação. *Âncora: cap. 4, seções 4.1 e 4.3; contexto: Grinsztajn et al. (2022), seção 5.*
### [Cuidado]
- Não diga "a dissertação mostra os três achados". Diga "a dissertação cita os três achados do artigo; os experimentos que os sustentam são do artigo, contexto da literatura".
- Não cite percentuais do exemplo de eletricidade do artigo nem a expressão "viés espectral": não foram conferidos na fonte primária.
- Não diga "toda tabela tem alvo irregular". Diga "é o que o artigo observou no regime dele: 45 datasets, com treino truncado em 10.000 amostras".

## c1 · c1-qps · P
### [Tela]
Título: "Três perguntas de pesquisa (RQ1 a RQ3 na dissertação)". QP1: o empate de acurácia entre as famílias sobrevive a um protocolo rigoroso (hold-out intocado, equivalência bayesiana, eixos de custo) e à geração 2026 de foundation models? (cenas 3 a 7). QP2: que artefato de decisão um benchmark com N realista sustenta, um roteador aprendido ou uma política por restrições, e como isso muda quando a decisão pondera acurácia e custo? (cena 8). QP3: o que a destilação transfere de um foundation model tabular em regressão, a que custo de serviço, e sob quais condições verificáveis a priori? (cena 9). Etiqueta [cap. 1].
### [Fala]
Três perguntas em cadeia, sobre três famílias: árvores, redes neurais e foundation models, os pré-treinados. Primeira: medindo com cuidado, elas empatam em acerto, mesmo com os modelos de 2026? Segunda: com 18 datasets, dá para aprender uma regra que escolhe o modelo? Terceira: o melhor modelo é lento; o que ele consegue ensinar a um barato? O professor é o TabPFN-2.5, e o aluno, um XGBoost. Antes, as contribuições.
### [Se perguntarem]
- **(G18)** Não entendi direito as perguntas. O que são protocolo rigoroso, N realista, artefato de decisão e verificável a priori? **R:** Protocolo rigoroso são as três coisas entre parênteses na tela: um conjunto de teste de 20% que nenhuma escolha de ajuste vê, um teste bayesiano capaz de afirmar equivalência e os custos medidos nas mesmas condições do acerto. N realista é o número de datasets, não o de linhas: cada dataset vira um único exemplo para quem quer aprender a escolher, e aqui são 18. Artefato de decisão é o instrumento que transforma o benchmark numa escolha: um roteador aprendido, que tenta prever a família vencedora, ou perguntas fixas, como latência e número de classes. Verificável a priori quer dizer checável antes de treinar. As três são perguntas de medição: nenhuma promete um vencedor, um recomendador ou que destilar funciona. *Âncora: cap. 1, seções 1.2 e 1.3; cap. 2, seção 2.6; cap. 3, seção 3.1.*
- **(G19)** A destilação de um foundation model num comitê de árvores, que é a parte mais original, não está nas perguntas? **R:** Está, é a terceira. Dito por extenso: o professor é o TabPFN, na versão 2.5, caro de servir, e o aluno é um XGBoost com 19 saídas, uma para cada quantil da previsão. O que eu afirmo é medido e modesto: o aluno fica com 12 a 19% da vantagem de CRPS do professor, na mediana, e a retenção é positiva em 16 de 20 datasets. O CRPS é a nota da distribuição prevista inteira, e eu o defino na cena 9. A previsão pontual, a média, não se transfere, e a cobertura dos intervalos fica dentro de 5 pontos do nominal em só 10 de 20. *Âncora: cap. 1, seções 1.3 e 1.4; cap. 6, seções 6.1, 6.3 e 6.4.*
- **(G34)** Você fala como se eu já soubesse tudo. Eu sou a banca e quero aprender. **R:** Tem razão. Nesta tela e na próxima eu só anuncio; a explicação vem na cena de cada assunto. Fico em uma frase por pergunta: medindo com cuidado, empata, e em 2026? Isso é das cenas 3 a 7. Com 18 datasets, dá para aprender a escolher? Cena 8. O que o modelo caro ensina a um barato? Cena 9. *Âncora: cap. 1, seção 1.3.*
### [Cuidado]
- Não diga "breakthrough", "descoberta" nem "primeira destilação de foundation model tabular". Para apresentar com orgulho e sem exagero, diga: "é uma contribuição original delimitada: a primeira evidência, até onde alcançam as verificações datadas deste trabalho, de que parte da forma da distribuição prevista por um foundation model tabular passa para um aluno de árvores. O ganho é pequeno, e eu digo o tamanho inteiro: 12 a 19% da vantagem de CRPS, na mediana, em 16 de 20 datasets".
- Não diga "o aluno aprende o que o professor sabe". Diga "parte do que o professor sabe sobre a forma da distribuição; a média não se transfere".
- Não cite só o 19%. A faixa é 12 a 19%, e o extremo de baixo, com aluno e controle reajustados, é a estimativa conservadora.
- Não diga "o roteador recomenda" ao ler a QP2. Diga "pergunto se dá para aprender a escolher; a resposta, na cena 8, é negativa".

## c1 · c1-r-qps · R · NOVA
### [Tela]
Título: "As três perguntas, em linguagem simples". Linhas: "QP1 · Medindo com cuidado, as famílias empatam em acerto? E em 2026?"; "QP2 · Com 18 datasets, dá para aprender a escolher o modelo?"; "QP3 · O que o modelo caro consegue ensinar a um barato?"; "N realista: o número de datasets, 18 · a priori: checável antes de treinar". Legenda: na QP3, o professor é o TabPFN-2.5 e o aluno é um XGBoost, um comitê de árvores; o que passa é parte da forma da distribuição, não a média.
### [Fala]
Se as perguntas formais ficaram densas, esta tela as traduz. Primeira: medindo com cuidado, as famílias empatam em acerto, e em 2026? Segunda: com 18 datasets, dá para aprender a escolher o modelo? Terceira: o que o modelo caro consegue ensinar a um barato? Dois termos. N realista é o número de datasets, aqui 18: é o tamanho da amostra de quem quer aprender a escolher. A priori quer dizer checável antes de treinar. Na terceira pergunta, o professor é o TabPFN-2.5 e o aluno é um XGBoost. O que passa é parte da forma da distribuição, não a média. Com isso, vou às contribuições.
### [Se perguntarem]
- **(G33)** Quer dizer que o aluno... o que ele aprende, de quem, e o que ganha? **R:** O aluno é um XGBoost com 19 saídas. Ele aprende do TabPFN, o professor, que olha cada linha do treino e devolve 19 quantis, a curva do que pode acontecer ali. O que ele ganha: em relação a um XGBoost idêntico treinado só com os rótulos reais, fica com uma distribuição prevista um pouco melhor, de 1,4 a 2,8% de CRPS na mediana, e continua respondendo em cerca de cem microssegundos por linha. O que ele não ganha: a previsão pontual não melhora, e os intervalos não saem calibrados por construção. *Âncora: cap. 6, seções 6.1 e 6.4; cap. 7, seção 7.1.*
- **(G18)** "A priori" quer dizer sem custo nenhum? **R:** Não. No arcabouço de decisão, quer dizer antes de treinar qualquer modelo. Na destilação, quer dizer antes de treinar o aluno: para medir a vantagem do professor é preciso rodá-lo uma vez sobre o treino, o que leva de minutos a poucas horas. E há um limite declarado: essa checagem foi verificada só na versão oráculo, com a vantagem medida no próprio conjunto de teste. *Âncora: cap. 5, seção 5.5; cap. 6, seção 6.9; cap. 1, seção 1.4.*
- **(G37)** [remissão] Predição conformal parece ligada a isso de distribuição e intervalos, e você não comenta. **R:** Volto a isso na cena 9. Em uma frase: é um ajuste feito por fora do modelo, num conjunto de calibração reservado, que corrige a largura dos intervalos. Na dissertação há um passo de calibração no estilo conformal, em piloto de 5 datasets, que aproximou a cobertura do aluno do valor nominal nos 5. Eu não atribuo a esse piloto a garantia formal do método padrão. *Âncora: cap. 6, seção 6.6; cap. 2, seção 2.4.*
### [Cuidado]
- Não diga "o que passa é o conhecimento do professor". Diga "parte da forma da distribuição, não a média".
- Não diga "a predição conformal garante a cobertura do meu aluno". Diga "um passo de calibração no estilo conformal, em piloto de 5 datasets".

## c1 · c1-contrib · P
### [Tela]
Título: "Cinco contribuições". Só títulos e palavras-chave, sem números além de "14 modelos, 18 datasets": (1) benchmark multicritério de 2026, com custo medido e complementaridade por instância; (2) teste independente da família KAN contra o elenco completo de GBDT, DL e foundation models; (3) arcabouço de decisão avaliado: roteador negativo sob LODO, políticas por regret, E2 (acurácia × latência); (4) destilação distribucional: resultado central, negativo pontual, fronteira de serviço, ablação OOF, E1, TabFM testado como professor, regra de decisão; (5) infraestrutura reprodutível e conduta: versões fixadas, hipóteses registradas, erratas públicas. Rodapé: dois relatórios técnicos, ainda sem revisão por pares, no repositório do projeto [cap. 1].
### [Fala]
São cinco. Um: medi 14 modelos em 18 datasets, em acerto e em custo. Dois: testei a família KAN contra todos, e ela fica atrás. Três: tentei aprender a escolher o modelo; com tão poucos datasets não funciona, e sobrou decidir por restrições. Quatro: um XGBoost que aprende com o TabPFN retém de 12 a 19% da vantagem do professor, na mediana, em 16 de 20 datasets, mas a cobertura do aluno fica fora da faixa em 10 de 20, e a média não se transfere. Cinco: hipóteses registradas antes e erros corrigidos em público. Começo pelas máquinas.
### [Se perguntarem]
- **(G20)** Calma: essas informações estão no slide? **R:** Na tela há só os títulos das cinco contribuições, cada um com palavras-chave, e uma linha final sobre os dois relatórios técnicos. Os únicos números da tela são 14 modelos e 18 datasets. Tudo o que eu disser além disso é comentário meu, e cada número volta na cena que o mostra: o benchmark nas cenas 3 a 7, a KAN na cena 4, o arcabouço na cena 8 e a destilação na cena 9. *Âncora: cap. 1, seção 1.4.*
- **(G28)** A contribuição 3 é um roteador que recebe o meu problema, por exemplo precificar produtos num supermercado, e recomenda um modelo com justificativa? **R:** Não, e essa é justamente a parte negativa da contribuição. Eu tentei construir esse recomendador: um modelo que olha características do dataset e prevê a família vencedora, e ele falhou quando testado em datasets que não viu. O que a dissertação entrega no lugar é um fluxograma de perguntas respondidas antes de treinar: preciso de resposta em microssegundos, tenho mais de dez classes, preciso de explicações auditáveis? Se nada disso vale, foundation model primeiro, comparado com um boosting ajustado. Esse fluxograma é uma síntese dos estudos, não uma política que eu avaliei, e eu o construo passo a passo na cena 8. *Âncora: cap. 1, seção 1.4; cap. 5, seções 5.2 e 5.5.*
- **(G32)** O item 4 virou uma sopa de siglas. O que são destilação distribucional, resultado central, negativo pontual e fronteira de serviço? **R:** Um de cada vez, e cada um tem a sua tela na cena 9. Destilação distribucional: o aluno aprende a curva inteira de 19 quantis do professor, não só um número. Resultado central: isso melhora o aluno em 16 de 20 datasets, com retenção mediana de 12 a 19% da vantagem de CRPS. Negativo pontual: ensinar só a média não adianta, e o aluno pontual vence o controle em só 4 de 20. Fronteira de serviço: comparo na mesma régua três jeitos de baratear o professor; o aluno é de 7,4 a 880 vezes mais rápido que o professor de contexto cheio, fator que está no relatório estendido, mas contra a configuração mais barata do professor que o supera em CRPS a diferença cai para 2,5 vezes em california e 27 vezes em year_prediction. *Âncora: cap. 6, seções 6.3, 6.4 e 6.5; os fatores 7,4 a 880 e 2,5 estão no relatório estendido.*
- **(G32)** E os outros termos do item 4: ablação OOF, E1, TabFM testado como professor e regra de decisão? **R:** Ablação OOF: OOF é rotular fora da dobra, para o professor não ver a linha que rotula; eu tirei essa proteção para ver o que ela protege, e é a calibração, não o acerto. E1: o aluno contra métodos clássicos que não precisam de professor; ele vence o melhor entre QRF e NGBoost em configuração padrão em 17 de 20, mas só 12 de 20 contra a melhor de quatro alternativas escolhida por um oráculo. TabFM testado como professor: para a distribuição ele não serve, porque a saída de regressão é um número só, e como professor da média ele repete o resultado negativo. Regra de decisão: checagens baratas antes de destilar, com um portão de vantagem que foi verificado só na versão oráculo. *Âncora: cap. 6, seções 6.1, 6.3, 6.6, 6.7 e 6.9.*
- **(G-I5)** O que é pré-registro, análise registrada, errata pública e relatório técnico sem revisão por pares? **R:** Pré-registro é escrever, antes de rodar o experimento, a hipótese e o critério que decide se ela passou, num documento com data, para o critério não ser escolhido depois do resultado. Análise registrada é um degrau abaixo: o desenho foi escrito antes de eu ler o resultado, mas sem carimbo de tempo independente que o prove; é o caso do E2. Errata pública é a correção de um erro meu feita num registro novo, sem apagar o histórico; há duas, sobre a identidade de datasets. Relatório técnico sem revisão por pares quer dizer que os dois textos derivados deste trabalho ainda não passaram por revisores externos. *Âncora: cap. 3, seções 3.1 e 3.2; cap. 5, seção 5.4; cap. 6, seção 6.2; cap. 1, seção 1.5.*
### [Cuidado]
- Não diga "roteador que recomenda", "roteador validado" nem "o framework recomenda". Diga "tentei aprender a escolher, falhou, e ficou um fluxograma de restrições, que é síntese".
- Não diga "TabFM como professor" sem completar. Diga "TabFM testado como professor: inviável na distribuição, negativo na média". O professor da parte que dá certo é o TabPFN-2.5.
- Não leia as siglas do item 4 em sequência. Diga a frase da contribuição e remeta à cena 9.
- Não diga "o aluno vence os métodos clássicos" sem os dois números: 17 de 20 contra o melhor de dois clássicos em configuração padrão, 12 de 20 contra o oráculo de quatro alternativas.
- Não diga "tudo foi pré-registrado". Diga "as hipóteses centrais foram registradas antes; o E2 é análise registrada; os critérios bayesianos foram fixados depois do início da análise e vêm com sensibilidade".

## c1 · c1-lacunas · R
### [Tela]
Tabela "Seis eixos, seis lacunas", com as colunas eixo, o que existe, lacuna atacada e onde. Eixos: GBDT × DL (cenas 4 a 7); avaliação de TFMs, com "números do proponente (TabFM)" (cenas 5 e 6); KAN em tabular (cena 4); serving de TFMs, com "TACO, CRUMB, MotherNet, FP8, isolados" (cena 9); destilação de TFMs, com "classificação (Pocket FM); pontual (Jeong et al., out. 2026)" (cena 9); seleção de algoritmos, com "meta-características desde Rice (1976)" (cena 8). Rodapé: "abertas até as verificações datadas · erosões parciais registradas (Poeta et al. em KAN; Jeong et al. na regressão pontual) [cap. 2, seção 2.8]". TFM é a sigla de foundation model tabular.
### [Fala]
Esta tabela diz, para seis frentes da literatura, o que já existia e o que faltava. Nenhuma lacuna é de ideia nova: todas são de medição sob o mesmo protocolo. Leio uma linha como exemplo. Na destilação de foundation models já existia a classificação, com o Pocket FM, e a regressão pontual, com Jeong e coautores, de outubro de 2026. Faltava a regressão distribucional, que é a minha. Duas lacunas foram ocupadas em parte por outros durante o projeto. Eu registrei e redelimitei, e por isso não reivindico a primeira destilação de foundation model tabular. Com o mapa posto, vou às máquinas.
### [Se perguntarem]
- **(G36)** O que são TACO, CRUMB, MotherNet e FP8, e o que quer dizer "isolados"? **R:** São quatro formas de acelerar foundation models, todas citadas e nenhuma rodada por mim. O TACO aprende a comprimir o contexto, segundo a dissertação para cerca de 1% do tamanho, com inferência até 94 vezes mais rápida. O CRUMB seleciona um contexto compacto por casamento de distribuições, sem retreinar o modelo. O MotherNet é uma hiper-rede que gera de uma vez um preditor rápido, e FP8 é fazer a conta da atenção com números de ponto flutuante de 8 bits, definição que vem do resumo do artigo e não da dissertação. "Isolados" quer dizer que cada trabalho compara a sua estratégia só com o modelo cheio, e nenhum mede destilar contra comprimir contra encolher o comitê nos mesmos conjuntos de teste. *Âncora: cap. 2, seções 2.2 e 2.7 (aceleração e serviço) e 2.8.*
- **(G36)** E Pocket FM e Jeong et al., na linha da destilação? **R:** O Pocket FM, de 2026, é o trabalho que estabelece a destilação de foundation models tabulares: treina alunos de árvores e uma rede em rótulos suaves de vários professores, em 153 datasets, só de classificação. Eu herdo dele a rotulagem fora da dobra e não reivindico a formulação "destilar um foundation model num aluno rápido". Jeong e coautores, de outubro de 2026, levam a destilação à regressão, mas só ao alvo pontual, com outros professores e outro protocolo, e relatam ganhos. Eles não tocam quantis, CRPS, calibração nem fronteira de estratégias. Como os ganhos deles convivem com o meu negativo pontual é uma reconciliação proposta, não demonstrada. *Âncora: cap. 2, seções 2.7 (destilação de TFMs) e 2.8; cap. 6, seção 6.3.*
- **(G36)** E Rice (1976), "erosão parcial" e Poeta et al.? **R:** Rice, em 1976, formulou o problema de seleção de algoritmos: prever o melhor algoritmo para um problema a partir de características medidas antes de rodar. É a origem da ideia de roteador que eu testo na cena 8. Erosão parcial quer dizer que outro trabalho ocupou parte de um espaço que eu pretendia ocupar, e a minha reivindicação encolheu para o que sobrou. Foram dois casos: Poeta e coautores, de 2024, anteciparam um teste independente de KAN contra MLP, sem árvores na comparação e com treino de dez épocas, e Jeong e coautores alcançaram a regressão pontual. Toda frase "nenhum trabalho faz isto" vale até a última busca registrada, de 23 de novembro de 2026. *Âncora: cap. 2, seções 2.6, 2.7 e 2.8.*
- **(N06)** Vocês dizem que TACO, CRUMB e os outros foram avaliados "isolados". Vocês os compararam entre si? **R:** Não. Eu não rodei TACO, CRUMB, MotherNet nem a quantização FP8. O que eu fiz foi medir, na mesma régua e nos mesmos conjuntos de teste, três alavancas: destilar, subamostrar o contexto, que é a forma mais simples de comprimir, e encolher o comitê interno do professor. A lacuna que ataco é a falta de comparação cruzada, e ataco com as versões simples. Comparar com os métodos publicados de compressão fica como limite. *Âncora: cap. 2, seção 2.7; cap. 6, seção 6.5; a frase sobre a subamostragem como variante mais simples está no relatório estendido.*
- **(G22, G23, G24, G25, G26, G27)** [remissão] KAN é Kolmogorov-Arnold? Como funciona, e qual é o papel dela aqui? **R:** Em uma frase: KAN é a rede de Kolmogorov-Arnold, uma família de 2024 que prometia superar as árvores; eu a testei contra o elenco completo, e ela fica no terço de baixo nas três tarefas, com a ressalva de que usei uma implementação adaptada e uma reimplementação. O desenho da rede eu explico na cena 2, e o resultado, com a ressalva, na cena 4. *Âncora: cap. 1, seção 1.4; cap. 2, seções 2.2 e 2.7; cap. 4, seção 4.4.*
### [Cuidado]
- Não diga "primeira destilação de foundation model tabular". Diga "o Pocket FM estabeleceu a destilação, em classificação; a minha parte é a regressão distribucional, até onde alcançam as verificações datadas".
- Não diga "superei" ou "comparei com" TACO, CRUMB, MotherNet ou FP8. Diga "citados, não rodados; o meu braço de compressão é subamostragem simples do contexto".
- Não diga que Jeong e coautores são "posteriores à conclusão dos experimentos". Diga "contemporâneos, de outubro de 2026, posteriores aos experimentos principais da destilação, de julho".
- Não recite "os quatro espaços de Rice" como citação do artigo: essa formulação vem de fonte secundária. Fique com "prever o melhor algoritmo a partir de características medidas antes".
- Não diga "lacunas" como certezas atemporais. Diga "abertas até a última busca registrada".

---

# Cena 2: As máquinas

> Tempo do caminho principal: 3,0 min · 7 paradas principais · 6 de reserva (3 delas novas)
> Ideia da cena em uma frase: antes de comparar 14 modelos, mostrar o que cada família calcula: a árvore e o comitê de árvores, as redes, a KAN, e o mapa do elenco com o corte entre núcleo e extensão.
> De onde venho e para onde vou: a cena 1 disse que as árvores são a referência em tabelas sem dizer o que é uma árvore; esta cena abre as máquinas por dentro, e a cena 3 mostra como compará-las sem se enganar.

## c2 · c2-cap · P
### [Tela]
Cartela da cena: "CENA 2 · As máquinas · O que cada família calcula, e o que cada uma custa?". Não há legenda nem número.
### [Fala]
Eu disse que os comitês de árvores são a referência, mas não disse o que é uma árvore. São três famílias: comitês de árvores, redes neurais e foundation models, modelos treinados de antemão. Abro as duas primeiras, começando pela árvore de decisão.
### [Se perguntarem]
- **(G03)** Você vai explicar como cada modelo funciona e por que o helena ficou de fora? **R:** Sim, em dois lugares. Nesta cena eu explico as árvores, o boosting e as redes. Na cena 5 eu explico os foundation models: o modelo pré-treinado recebe a tabela rotulada e a linha nova de uma vez e prevê sem ajustar pesos. É lá que o helena volta: o pré-treino desses modelos só gerou problemas com até 10 classes, e o helena tem 100. A regra prática reaparece no fluxograma da cena 8: mais de 10 classes exclui os foundation models. *Âncora: cap. 2, seção 2.2 (limites herdados do pré-treino); cap. 5 (limites arquiteturais); cap. 7, Tabela 7.1.*
- **(G-C1)** Então a arquitetura desses modelos não comporta 100 classes? **R:** Eu diria de outro jeito: é um limite nativo das versões usadas, herdado do pré-treino. O TabPFN 2.5 e o TabFM 1.0.1 foram pré-treinados com problemas de até 10 classes, e as bibliotecas recusam mais do que isso. Não é uma impossibilidade: a dissertação registra que o TabPFN tem uma extensão oficial, o ManyClassClassifier. Eu não a usei porque o que está sob teste é o modelo na forma nativa, e porque a célula vazia mostra uma restrição real de decisão. *Âncora: cap. 2, seção 2.2; cap. 3, seções 3.3 e 3.9.*
### [Cuidado]
- Não diga "a arquitetura não comporta 100 classes". Diga "limite nativo das versões usadas, herdado do pré-treino; nativo, não impossibilidade".
- Não diga "o que cada uma custa" como promessa desta cena: o custo medido só aparece na cena 7. Diga "o custo fica para a cena do preço".

## c2 · c2-arvore · P
### [Tela]
Desenho de uma árvore de decisão, com a frase "perguntas simples, uma por vez, até a folha". Legenda: "Uma árvore faz perguntas simples, uma coluna e um limiar por vez, até chegar a uma folha com a previsão." Sem números.
### [Fala]
A árvore de decisão faz perguntas simples até uma folha, que guarda a previsão. Cada pergunta é um corte: uma coluna e um limiar, que dividem as linhas em dois grupos. Num exemplo inventado, dez clientes, cinco pagaram. O corte "idade maior que 40?" isola cinco, quatro deles pagadores: quem cai ali recebe 80% de chance de pagar. O treino escolhe, em cada nó, o corte que melhor separa. Sozinha, a árvore é fraca; por isso se somam muitas.
### [Se perguntarem]
- **(G04)** Como funcionam essas árvores, e por que vão bem em dados tabulares? **R:** Cada pergunta olha uma coluna e um limiar, por exemplo "renda maior que 3 mil?", e a folha guarda a previsão. A explicação usual para irem bem em tabelas tem três partes: cada pergunta respeita o significado de uma coluna, a escala das colunas não importa, e uma coluna inútil simplesmente não é escolhida. A dissertação chama isso de "explicação usual"; ela não testa esse mecanismo. E "melhor" pede cuidado: no meu benchmark o topo do núcleo é um empate, e na grade de 14 o TabFM lidera o rank médio, sem separação confirmada pelos testes. *Âncora: cap. 2, seções 2.1 e 2.2; cap. 4, seções 4.1 e 4.4; o parágrafo completo das razões está no relatório estendido, cap. 2.*
- **(G05)** Como é treinada uma árvore dessas? **R:** De cima para baixo, por busca gulosa. No primeiro nó, o algoritmo testa cada coluna e cada limiar candidato, mede quanto aquele corte melhora a previsão e fica com o melhor. Depois repete a busca dentro de cada um dos dois grupos, até bater num limite, como a profundidade máxima. Gulosa quer dizer que cada corte é o melhor naquele momento, sem garantia de que a árvore inteira seja a melhor possível. No meu trabalho, a profundidade foi buscada entre 3 e 12. *Âncora: relatório estendido, cap. 2 (frase da busca gulosa); Apêndice A, espaços de busca; contexto da literatura: Breiman et al. (1984).*
- **(G06)** Dá um exemplo simples, com conta? **R:** Num exemplo inventado, dez clientes, cinco pagaram e cinco não, e duas colunas, idade e renda. O corte "idade maior que 40" deixa de um lado cinco pessoas com quatro pagadores e, do outro, cinco pessoas com um pagador. O corte "renda maior que 3 mil" deixa os grupos mais misturados: seis pessoas com quatro pagadores e quatro pessoas com um. A árvore fica com a idade, porque os grupos saem mais puros, e repete a busca dentro de cada grupo. Os números são ilustração minha, não dados do trabalho; a conta da pureza está na tela de reserva seguinte. *Âncora: ilustração (dados inventados); exemplo real, com a árvore do adult, no relatório estendido, cap. 2.*
- **(G-C3)** Precisa normalizar as colunas antes de treinar uma árvore? **R:** Não. A árvore só usa a ordem dos valores de cada coluna: perguntar "idade maior que 30" é o mesmo que perguntar pelo logaritmo da idade. Isso se chama invariância a transformações monótonas, isto é, a mudanças de escala que preservam a ordem. O limite: vale para cada coluna separadamente, não para misturas de colunas nem para transformações do alvo. *Âncora: cap. 2, seção 2.2.*
### [Cuidado]
- Não diga "a árvore é boa porque overfita". Diga "a árvore representa funções constantes por partes: um salto verdadeiro da regra custa um único corte".
- Não diga "árvores vencem em tabelas" como resultado meu. Diga "é a explicação usual da literatura; o meu trabalho mede se a vantagem ainda existe".
- Diga sempre "num exemplo inventado" antes dos dez clientes.

## c2 · c2-r-corte · R · NOVA
### [Tela]
Título "Como a árvore escolhe o corte". Três passos: "1 · Listar cortes candidatos em cada coluna: n valores distintos, n−1 pontos médios"; "2 · Medir cada corte: queda de impureza (Gini) ou de variância na regressão"; "3 · Ficar com o melhor e repetir dentro de cada filho". Depois: "Na prática, XGBoost e LightGBM testam só fronteiras de histograma (256 e 255 faixas)" e "contexto da literatura · Gini é o critério da árvore isolada, não do XGBoost". Legenda: a árvore é construída de cima para baixo, por busca gulosa.
### [Fala]
Como a árvore escolhe a pergunta? Em três passos. Primeiro, lista os cortes candidatos: uma coluna com n valores distintos dá n menos um pontos médios. Segundo, mede cada corte pela impureza de Gini, que diz quão misturadas estão as classes num grupo e vale zero no grupo puro. No exemplo inventado dos dez clientes, a mistura inicial tem Gini 0,50; o corte da idade leva a 0,32 e o da renda, a 0,417. Fica a idade. Terceiro, repete a busca dentro de cada filho. Isso é contexto da literatura e vale para a árvore isolada. No boosting, que vem agora, a medida do corte é outra.
### [Se perguntarem]
- **(G07)** Como se sabe se uma coluna separa melhor que a outra? **R:** Medindo a pureza dos grupos depois do corte. Em classificação, as duas medidas clássicas são o índice de Gini e a entropia: as duas valem zero num grupo puro e são máximas na mistura meio a meio. Em regressão, a medida é a variância do alvo dentro do grupo. O melhor corte é o que mais reduz a impureza, pesando cada filho pelo seu tamanho. Isso é contexto da literatura e vale para a árvore isolada; no XGBoost o critério é um ganho calculado com as derivadas da perda. *Âncora: contexto da literatura, Breiman et al. (1984) e Hastie et al. (2009); relatório estendido, cap. 2 (nomeia Gini, entropia e redução de variância); a versão curta não os nomeia.*
- **(G08)** Como se escolhem os números de corte numa coluna contínua? **R:** Na forma clássica, ordeno os valores e testo um corte entre cada par de vizinhos distintos: n valores distintos dão n menos um candidatos, em geral no ponto médio. Com milhões de linhas isso fica caro. As implementações modernas agrupam cada coluna em faixas, um histograma, e só testam as fronteiras das faixas. Nas versões que usei valem os padrões das bibliotecas: 256 faixas no XGBoost e 255 no LightGBM. Eu não ajustei esse número, e a dissertação não o discute. *Âncora: contexto, documentação oficial do XGBoost e do LightGBM lida em 07/12/2026; configs/models.yaml (sem max_bin nem tree_method); cap. 2, seção 2.2 (cita histogramas só para o LightGBM).*
- **(G09)** Duas colunas com 5 valores cada dão 8 cortes, e eu calculo o Gini em cada um? **R:** Isso, no primeiro nó. Cinco valores distintos dão quatro lugares para cortar; duas colunas, oito candidatos. Calculo a queda de impureza dos oito e fico com o melhor. Depois a busca recomeça dentro de cada filho, só com as linhas que caíram ali, e a mesma coluna pode voltar mais abaixo com outro limiar. No XGBoost a conta em cada candidato não é o Gini, é o ganho, mas a mecânica de varrer os candidatos é a mesma. *Âncora: contexto da literatura, Breiman et al. (1984); a conta 2 × 4 = 8 é aritmética; relatório estendido, cap. 2.*
- **(G06)** De onde saem o 0,50, o 0,32 e o 0,417? **R:** Do exemplo inventado. O Gini é 1 menos a soma dos quadrados das proporções. Na raiz, meio a meio: 1 menos 0,25 menos 0,25, que dá 0,50. No corte da idade, cada lado tem proporções 0,8 e 0,2: 1 menos 0,64 menos 0,04, que dá 0,32. No corte da renda, um lado dá 0,375 e o outro 0,444; pesando pelos tamanhos, 4 e 6 em 10, dá 0,417. A idade reduz a impureza em 0,18 e a renda em 0,083. *Âncora: ilustração (dados inventados, contas feitas à mão).*
### [Cuidado]
- Não diga "o XGBoost escolhe o corte pelo Gini". Diga "o Gini é a intuição da árvore isolada; o XGBoost usa o ganho com gradiente e hessiana".
- Não diga "cerca de 256 faixas nos dois". Diga "256 no XGBoost e 255 no LightGBM, padrões das bibliotecas, que eu não ajustei".
- Os números do Gini são do exemplo inventado. Não os apresente como resultado.

## c2 · c2-boost · L1 · P
### [Tela]
A fórmula "F_m = F_{m−1} + ν·h_m", um contador que começa em "1 árvore" e a etiqueta [1.3]. Legenda: "Gradient boosting soma árvores pequenas: cada nova ajusta o que as anteriores ainda erram, com um passo ν que encolhe a correção."
### [Fala]
O gradient boosting, o reforço por gradiente, soma árvores rasas, de poucas perguntas, em sequência. Cada árvore nova é treinada no que o comitê ainda erra, e a correção entra multiplicada por um passo pequeno, o ni da fórmula. XGBoost, LightGBM e CatBoost implementam essa ideia: são os GBDTs, a primeira família. A segunda são as redes.
### [Se perguntarem]
- **(G-C3)** O que são viés e variância aqui, e por que usar árvores rasas? **R:** Viés é errar por simplicidade: a árvore rasa divide todo mundo em poucos grupos e erra sempre do mesmo jeito. Variância é errar por instabilidade: a árvore funda muda muito se os dados mudam um pouco. O boosting parte de árvores rasas, que são estáveis, e reduz o viés somando correções. A variância fica contida porque cada árvore é pequena e o passo é pequeno. *Âncora: cap. 2, seção 2.2; contexto: Hastie et al. (2009).*
- **(G-C3)** Para que serve a taxa de aprendizado, e como se decide o número de árvores? **R:** A taxa, o ni, encolhe a correção de cada árvore: passos menores pedem mais árvores, mas regularizam. O número de árvores eu não chuto: a parada antecipada interrompe o treino quando a métrica na validação fica 50 rodadas sem melhorar. No meu protocolo, a taxa foi buscada entre 0,005 e 0,3 e o número de árvores entre 100 e 2.000, com 100 tentativas de busca por GBDT. Alguns valores escolhidos encostam no teto de 2.000, e isso está declarado como limitação. *Âncora: cap. 2, seção 2.2; cap. 3, seção 3.4; Apêndice A, espaços de busca.*
- **(A02)** Qual a diferença entre bagging e boosting? **R:** O bagging, cujo exemplo mais conhecido é a floresta aleatória, treina árvores fundas em paralelo, em amostras perturbadas dos dados, e tira a média: reduz a variância. O boosting faz o caminho contrário: árvores rasas em sequência, cada uma corrigindo o erro acumulado, e soma as correções: reduz o viés. Os três modelos de árvore do meu elenco são boosting. A parte do bagging está no relatório estendido, não na versão curta. *Âncora: cap. 2, seção 2.2 (boosting); relatório estendido, cap. 2 (bagging); contexto: Hastie et al. (2009).*
- **(N07)** A parada antecipada dos GBDTs olha para o conjunto de teste? **R:** Não. O hold-out de 20% é separado antes de tudo, e nenhuma etapa de seleção o observa. A parada antecipada usa um conjunto de validação tirado do pool de desenvolvimento: no ajuste final, o pool é dividido em 90% de treino e 10% de validação. Todo número de desempenho que eu reporto vem do hold-out. *Âncora: cap. 3, seção 3.4.*
### [Cuidado]
- Não diga "o boosting não tem problema de variância". Diga "árvores demais com passo grande ajustam ruído; por isso a taxa e a parada antecipada entram no ajuste".
- A letra da fórmula é a grega ν, lida "ni". Não a leia como "v".
- Não diga "cada árvore corrige os resíduos" como regra geral. Diga "cada árvore ajusta o que o comitê ainda erra; no erro quadrático, isso são os resíduos".

## c2 · c2-boost · L2 · R
### [Fala]
Mesma tela; sigo.

## c2 · c2-gbdts · R
### [Tela]
Título "Três implementações, três ideias": "XGBoost / objetivo regularizado", "LightGBM / crescimento folha a folha", "CatBoost / estatísticas de alvo ordenadas", e a frase "a hipótese nula contra a qual toda proposta nova se mede", com a etiqueta [1.4]. A legenda repete as três ideias.
### [Fala]
Os três fazem a mesma soma de árvores; diferem em como constroem cada árvore. O XGBoost escreve um objetivo regularizado, que penaliza árvores complicadas. O LightGBM cresce a árvore folha a folha, abrindo sempre a folha de maior ganho. O CatBoost cuida das colunas categóricas: codifica cada categoria pela média do alvo usando só os exemplos anteriores, para a resposta não vazar. Na dissertação, os três fazem o papel de hipótese nula: toda proposta nova se mede contra eles. Se quiserem, a próxima tela mostra a conta que o XGBoost faz em cada corte.
### [Se perguntarem]
- **(A03)** XGBoost, LightGBM e CatBoost não são a mesma coisa? **R:** Os três fazem gradient boosting de árvores e diferem na construção de cada árvore. O XGBoost usa um objetivo regularizado. O LightGBM cresce folha a folha; nas versões usadas, ele e o XGBoost cortam sobre histogramas. O CatBoost usa estatísticas de alvo ordenadas e boosting ordenado, contra um vazamento sutil do alvo. No meu protocolo isso tem consequência prática: só o CatBoost recebe as categorias de forma nativa; o XGBoost e o LightGBM as recebem em codificação ordinal. *Âncora: cap. 2, seção 2.2; cap. 3, seção 3.5.*
- **(A03)** Que vazamento é esse que o CatBoost evita? **R:** Num exemplo inventado: se eu codifico o bairro pela média do alvo em todas as linhas daquele bairro, a média inclui a resposta da própria linha. Com poucas linhas no bairro, a codificação quase entrega a resposta, e o modelo aprende no treino algo que não terá no teste. O CatBoost calcula a média só com os exemplos anteriores numa ordem sorteada. *Âncora: cap. 2, seção 2.2 ("ordered target statistics and ordered boosting"); detalhe no relatório estendido, cap. 2; o exemplo é ilustração.*
- **(G08)** Histograma é exclusividade do LightGBM? O seu XGBoost faz busca exata? **R:** Não é exclusividade. Nas versões que usei, o XGBoost também trabalha com histogramas por padrão, com 256 faixas, e o LightGBM com 255. O que distingue o LightGBM é a ordem de crescimento, folha a folha. A dissertação registra que, nas versões usadas, os dois cortam sobre histogramas, e não discute o número de faixas; eu não variei esse parâmetro. *Âncora: contexto, documentação oficial das duas bibliotecas (07/12/2026); configs/models.yaml; cap. 2, seção 2.2.*
- **(A03)** E as outras técnicas do LightGBM e do CatBoost, como amostragem por gradiente e árvores simétricas? **R:** A dissertação não entra nesses mecanismos: descreve cada biblioteca por uma ideia. Eu prefiro não detalhar de memória o que o texto não sustenta. O que importa para o protocolo está dito: os três são ajustados com 100 tentativas cada, e só o CatBoost trata categorias de forma nativa. *Âncora: cap. 2, seção 2.2; cap. 3, seções 3.4 e 3.5.*
### [Cuidado]
- Não diga "só o LightGBM usa histogramas". Diga "os dois usam por padrão nas versões do trabalho; o LightGBM se distingue pelo crescimento folha a folha".
- Não ordene os três entre si. Os números do trabalho não autorizam dizer qual dos três GBDTs é o melhor.

## c2 · c2-r-ganho · R · NOVA
### [Tela]
Título "O critério de corte do XGBoost". Uma fórmula: "Ganho = ½ [ G_L²/(H_L+λ) + G_R²/(H_R+λ) − (G_L+G_R)²/(H_L+H_R+λ) ] − γ". Duas linhas: "G e H: somas do gradiente e da hessiana da perda em cada lado" e "valor da folha: w* = −G/(H+λ) · contexto da literatura (Chen e Guestrin, 2016)". Legenda: no boosting o corte não é escolhido pelo Gini; com perda quadrática e λ = 0, equivale à redução de variância.
### [Fala]
No boosting, o corte não é escolhido pelo Gini. Cada linha carrega dois números: o gradiente, que diz para que lado e quanto a previsão atual erra, e a hessiana, que diz quão curva é a perda ali. Para cada corte candidato, o XGBoost soma gradientes e hessianas de cada lado, o G e o H da fórmula, e calcula o ganho: quanto a perda cai com os dois filhos, comparada com o nó inteiro. Fica o corte de maior ganho. Com erro quadrático e lambda zero, isso volta a ser a redução de variância. É contexto da literatura; a dissertação não reproduz a fórmula. Volto às famílias.
### [Se perguntarem]
- **(G-C2)** No XGBoost, a árvore escolhe o corte pelo Gini? **R:** Não. O Gini é a intuição da árvore isolada. No XGBoost, cada corte candidato recebe um ganho: somam-se gradientes e hessianas à esquerda e à direita, e mede-se quanto a perda regularizada cai com os dois filhos em relação ao nó sem dividir, menos uma penalidade por folha nova, o gama. Se nenhum ganho é positivo, o nó não divide. Isso é contexto da literatura, de Chen e Guestrin, 2016; a dissertação diz só "objetivo regularizado" e não traz a fórmula. *Âncora: contexto da literatura, Chen e Guestrin (2016), na bibliografia; fórmula conferida no tutorial oficial do XGBoost em 07/12/2026; cap. 2, seção 2.2.*
- **(G-C2)** Dá um exemplo numérico do ganho? **R:** Num exemplo inventado, com erro quadrático e lambda igual a 1: quatro alvos, 1, 2, 6 e 7, e previsão atual 4 para todos. Os gradientes são 3, 2, menos 2 e menos 3, e cada hessiana vale 1. Separar 1 e 2 de 6 e 7 dá ganho 8,33. Separar o 1 dos outros três dá 3,375. Vence o primeiro corte, e as folhas valem menos 1,67 e mais 1,67, um pouco encolhidas pelo lambda. *Âncora: ilustração (dados inventados, contas feitas à mão sobre a fórmula de Chen e Guestrin, 2016).*
- **(G-C2)** O que são o gradiente e a hessiana numa classificação? **R:** São a primeira e a segunda derivadas da perda na previsão atual. Na perda logística, o gradiente de uma linha é a probabilidade prevista menos o rótulo, e a hessiana é a probabilidade vezes um menos a probabilidade. No erro quadrático, o gradiente é a previsão menos o alvo e a hessiana vale 1, então H é só a contagem de linhas. Por isso, com erro quadrático e lambda zero, o ganho vira a redução de variância. *Âncora: contexto da literatura, Chen e Guestrin (2016).*
- **(N08)** Na fórmula há um gama e um lambda. Que valores eles tiveram no seu trabalho? **R:** O lambda, a penalidade sobre o valor das folhas, foi ajustado pelo Optuna em cada dataset, numa faixa de dez elevado a menos oito até dez, em escala logarítmica, junto com a penalidade L1. O gama, o ganho mínimo para dividir, não está no meu espaço de busca: ficou no padrão da biblioteca, que é zero. Quem segura o crescimento da árvore são a profundidade máxima, o peso mínimo no filho, a subamostragem e a parada antecipada. Os valores escolhidos por dataset estão nos arquivos de resultado, não na dissertação. *Âncora: Apêndice A, espaços de busca; configs/models.yaml; padrão do gama: documentação do XGBoost (contexto).*
### [Cuidado]
- Não diga "a dissertação deriva o ganho do XGBoost". Diga "é matemática padrão da literatura; a dissertação diz só objetivo regularizado".
- Não cite o número da equação no artigo de Chen e Guestrin: ele não foi conferido no PDF.
- Não diga "o gama poda as minhas árvores". No meu espaço de busca o gama ficou em zero.

## c2 · c2-redes · P
### [Tela]
Dois esquemas. O primeiro, "linha → camada → camada → ŷ", com "MLP · RealMLP · TabM". O segundo, "col A, col B, col C ⇄ atenção ⇄ ŷ", com "TabNet · FT-Transformer · SAINT · STab". Embaixo: "a questão nunca foi expressividade, e sim se o treino encontra soluções tão boas", com a etiqueta [1.5]. Legenda (texto novo): MLPs modernos (RealMLP, TabM) e atenção sobre os atributos (TabNet, FT-Transformer, SAINT, STab).
### [Fala]
As redes neurais vêm em duas linhagens. Na do MLP, o perceptron multicamadas, a linha atravessa camadas de pesos e ativações fixas. A outra usa atenção sobre os atributos: TabNet, FT-Transformer, SAINT e STab. No papel, a rede representa qualquer função contínua; a dúvida é se o treino encontra soluções tão boas quanto as das árvores. Há ainda a KAN.
### [Se perguntarem]
- **(A04)** O que o RealMLP e o TabM trazem de novo sobre um MLP comum? **R:** O RealMLP não muda a arquitetura de fundo: muda a receita, com embeddings numéricos, agendamento, regularização e pré-processamento. O TabM obtém o efeito de um comitê de MLPs perto do custo de um só, porque as sub-redes compartilham a maior parte dos pesos. Os dois mostram que boa parte da desvantagem histórica do MLP era de receita. *Âncora: cap. 2, seção 2.2.*
- **(A04)** E o que fazem TabNet, FT-Transformer, SAINT e STab? De onde vêm as 64 passagens do STab? **R:** O TabNet combina atenção com uma seleção esparsa e aprendida de atributos. O FT-Transformer transforma cada coluna num token e roda um Transformer padrão. O SAINT acrescenta atenção entre linhas do lote. O STab é estocástico: a cada passagem a rede sorteia unidades, e a previsão é a média de 64 passagens. Esse custo aparece na latência: no adult, 8.645 microssegundos por linha, acima dos 7.416 do TabPFN. *Âncora: cap. 2, seção 2.2; cap. 4, seção 4.2.*
- **(A05)** O que quer dizer "a questão nunca foi expressividade"? **R:** Expressividade é o conjunto de funções que o modelo consegue representar. Há um resultado clássico, a aproximação universal: um MLP com largura suficiente aproxima qualquer função contínua. Isso é contexto da literatura, de Hornik e coautores, 1989. O teorema diz que a solução existe; não diz que o treino, com dados finitos e colunas heterogêneas, vai encontrá-la. Essa é a questão em tabelas, e o RealMLP e o TabM reforçam a leitura, porque melhoram a receita de treino, não a capacidade de representar. *Âncora: cap. 2, seção 2.2 (a frase); contexto: Hornik et al. (1989), citado no relatório estendido.*
- **(N09)** O FT-Transformer e o TabM têm embeddings próprios para categorias. Você os usou? **R:** Não. No meu protocolo todas as redes recebem a mesma entrada: números padronizados e categorias em one-hot, com teto de 50 por coluna. Os embeddings categóricos nativos das duas arquiteturas ficaram desligados. Isso manteve o pré-processamento uniforme, mas pode ter custado desempenho em datasets mistos; esse efeito eu não medi, e a dissertação não o discute. No amazon_employee, a codificação é tratada como explicação candidata, não como causa testada. *Âncora: cap. 3, seção 3.5; cap. 4, seção 4.1; código em src/models/ft_transformer.py e src/models/tabm_model.py.*
### [Cuidado]
- Não diga "atenção entre colunas" para os quatro. Diga "atenção sobre os atributos": o TabNet combina atenção com seleção esparsa de atributos.
- Não diga "redes não conseguem aprender tabelas". Na multiclasse deste benchmark, STab e TabM têm rank médio 3,67 contra 6,0 do XGBoost, leitura descritiva com 3 datasets.
- Não diga "usei os modelos como nos artigos". Diga "mesma entrada para todas as redes; embeddings categóricos nativos desligados".

## c2 · c2-kan · P
### [Tela]
Dois desenhos lado a lado. À esquerda, "MLP: pesos nas arestas", com os números 0,8, −1,2 e 0,4 nas ligações e um nó Σ. À direita, "KAN: funções nas arestas", com curvas nas ligações. Frase: "numa KAN, as funções aprendidas ficam nas arestas; os nós só somam", com a etiqueta [1.6]. Legenda: a KAN inverte o desenho do MLP; aqui ela é testada contra o elenco completo.
### [Fala]
KAN é a rede de Kolmogorov-Arnold, de 2024. No MLP, cada ligação multiplica o número que passa por um peso, e o neurônio aplica uma função fixa. A KAN inverte: cada ligação aplica ao número uma curva aprendida, e o neurônio só soma. Ela entrou como teste independente, porque os artigos alegavam superar as árvores. O resultado, negativo, fica para a cena 4.
### [Se perguntarem]
- **(G22)** KAN é Kolmogorov-Arnold? Qual é o papel dela na dissertação, e vocês mexeram muito nela? **R:** Sim, é a rede de Kolmogorov-Arnold. Ela entra na extensão de 2026, junto com o TabKAN e o TabFM, como teste independente, e o resultado é negativo: KAN e TabKAN ficam no terço de baixo nas três tarefas, embora sejam rápidas de servir, de 2,3 a 3,1 microssegundos por linha. Eu não inventei nada na KAN: usei uma implementação pública com duas adaptações declaradas, e o TabKAN foi reimplementado a partir do artigo. Por isso o resultado fraco mistura método e implementação, e eu digo isso. *Âncora: cap. 1, seção 1.4; cap. 3, seção 3.3; cap. 4, seção 4.4.*
- **(G23)** Por que fazer um teste independente da KAN? **R:** Porque as alegações eram fortes e a evidência, estreita. O artigo original se concentra em problemas científicos, não em tabelas. O artigo do TabKAN alega superar o XGBoost, mas em datasets pequenos, sem regressão, e com um XGBoost que parece mal ajustado: AUC 0,726 no credit_g, onde o meu ajuste obtém 0,767. Uma crítica de paridade de custo encontra o MLP vencendo em seis de oito tarefas. E a avaliação independente em tabelas, de Poeta e coautores, não tinha árvores na comparação e treinava só dez épocas. Esses números são os que a dissertação cita dos artigos. *Âncora: cap. 2, seções 2.2 e 2.7.*
- **(G24)** Então são funções customizadas em cada célula da rede, em vez de ReLU? **R:** Quase, mas o lugar é outro. Na rede comum, a função fixa, como a ReLU, fica no neurônio e é a mesma para todos. Na KAN, a função aprendida fica na ligação entre dois neurônios, e cada ligação tem a sua. O neurônio só soma os valores que chegam. Então é uma curva por ligação, não uma função por neurônio. *Âncora: cap. 2, seção 2.2; código em src/models/efficient_kan.py.*
- **(G26)** Passam funções pelas conexões? **R:** Não. O que passa é um número, como em qualquer rede. Na rede comum, a conexão multiplica o número por um peso; na KAN, a conexão aplica a sua curva ao número e entrega outro número. Num exemplo inventado: entradas 0,5 e menos 1, uma ligação que aprendeu o quadrado e outra que aprendeu o valor absoluto. O nó recebe 0,25 mais 1 e entrega 1,25, sem aplicar mais nada. *Âncora: cap. 2, seção 2.2; o exemplo é ilustração.*
### [Cuidado]
- Não diga "a KAN é ruim". Diga "as alegações dos artigos não se reproduzem nas reimplementações deste trabalho, sob este protocolo".
- Não diga "primeiro teste da KAN em tabelas". Diga "até onde alcança a verificação datada, o primeiro teste da família contra a grade completa de GBDT, redes e foundation models"; Poeta et al. (2024) são anteriores na comparação de KAN contra MLP.
- Não diga "passam funções pelas ligações". Diga "passam números; cada ligação aplica a sua curva".

## c2 · c2-r-kan · R · NOVA
### [Tela]
Título "MLP contra KAN, na conta (5-10-1)". Mini-tabela com duas colunas, "MLP 5-10-1" e "KAN 5-10-1". Arestas: "60 pesos" e "60 curvas". Números aprendidos: "71 (60 pesos + 11 vieses)" e "600 (10 por curva, grade de 5)". Não linearidade: "10 ativações fixas, nos nós" e "nas arestas; os nós só somam". Legenda: pelas arestas passam números; as curvas são aprendidas no treino e depois ficam congeladas.
### [Fala]
Para ver a diferença na conta, tomo uma rede com cinco entradas, dez neurônios escondidos e uma saída. No MLP são cinquenta mais dez ligações, 60 pesos, mais 11 vieses: 71 números aprendidos, e dez ativações fixas. Na KAN do mesmo formato são 60 curvas, e cada curva, na implementação que usei, com grade de cinco intervalos, guarda dez números: 600. Mesmo formato não é mesmo custo. E as curvas não mudam para sempre: são aprendidas no treino e depois ficam congeladas, como os pesos de qualquer rede. Com isso, volto ao elenco completo.
### [Se perguntarem]
- **(G27)** De onde saem os 71 e os 600? **R:** No MLP 5-10-1: 5 vezes 10 mais 10 vezes 1 dá 60 pesos, e 10 mais 1 dá 11 vieses. Na KAN, cada curva é uma parte base mais uma spline, e na implementação que usei isso dá dez números por ligação com grade de 5: 60 vezes 10, 600. Fora da tela há mais 30 números da normalização, 630 no total. A grade foi buscada entre 3, 5, 10 e 20, o que dá de 480 a 1.500 números nas camadas KAN. A contagem foi feita instanciando o código do repositório. *Âncora: contagem sobre src/models/efficient_kan.py e src/models/kan_model.py (artefato); Apêndice A (ordem 3, base SiLU, grade); forma da aresta: contexto, Liu et al. (2024).*
- **(G27)** As funções ficam mudando para sempre? **R:** Não. Os coeficientes de cada curva são parâmetros treinados por descida de gradiente e ficam fixos na hora de prever, como os pesos de qualquer rede. O que a conta mostra é outra coisa: mesmo formato não é mesmo custo. Nesta implementação, a KAN 5-10-1 tem de 7 a 21 vezes mais parâmetros que o MLP 5-10-1, e esse é o ponto da crítica de paridade. A conta não autoriza concluir nada sobre acurácia. *Âncora: artefato (contagem no código); cap. 2, seção 2.2 (crítica de paridade).*
- **(G25)** Isso não é meio série de Fourier? **R:** O parentesco existe: nos dois casos uma função complicada vira soma de funções simples com coeficientes ajustáveis. Há duas diferenças. Na série de Fourier as peças são senos e cossenos, que valem no domínio inteiro; na KAN original são B-splines, pedaços de polinômio que só existem num trecho, então o ajuste é local. E a KAN compõe em camadas, funções de somas de funções. A dissertação não discute Fourier: isto é contexto da literatura. O que ela registra é que o TabKAN troca a base por polinômios de Chebyshev, a variante que usei. *Âncora: contexto da literatura, Liu et al. (2024); cap. 2, seção 2.2; Apêndice A (variante ChebyKAN fixada).*
- **(G23)** O que diz o teorema de Kolmogorov-Arnold? **R:** Em palavras simples: toda função contínua de várias variáveis, num domínio limitado, pode ser escrita com somas e funções de uma variável só. A KAN se inspira nisso ao pôr funções de uma variável nas ligações e deixar os nós só somarem. Isso é contexto da literatura; a dissertação cita o teorema sem desenvolvê-lo. *Âncora: cap. 2, seção 2.2; contexto: Liu et al. (2024), Kolmogorov (1957) e Arnold (1957), na bibliografia.*
### [Cuidado]
- Não diga "as funções ficam em eterna transformação". Diga "são aprendidas no treino e congeladas depois".
- Não diga "60 pesos" como total do MLP. Diga "60 pesos mais 11 vieses, 71".
- Não diga "a KAN é uma série de Fourier" nem "testei uma KAN de Fourier". Diga "a ideia de base ajustável é a mesma; a KAN usa base local e compõe em camadas; a variante de base global que testei foi a de Chebyshev, o TabKAN".

## c2 · c2-mapa · P
### [Tela]
O mapa do elenco em três blocos: "Gradient boosting (3)": XGBoost, LightGBM, CatBoost. "Deep learning (9)": MLP, RealMLP, TabM, TabNet, FT-Transformer, SAINT, STab, KAN, TabKAN. "Foundation models (2)": TabPFN, TabFM. Embaixo: "contorno quente = extensão de 2026 (TabFM, KAN, TabKAN) · o TabPFN pertence ao núcleo de 11", com a etiqueta [1.7].
### [Fala]
Este é o elenco: três de gradient boosting, nove redes e dois foundation models, o TabPFN e o TabFM. O contorno quente marca a extensão de 2026: TabFM, KAN e TabKAN. Os outros 11 são o núcleo, a primeira fase. O empate é medido no núcleo, e a virada aparece na grade de 14.
### [Se perguntarem]
- **(A06)** O que são o núcleo de 11 e a extensão de 2026? Por que o TabPFN, que é foundation model, está no núcleo? **R:** O benchmark foi feito em duas fases. A primeira tinha 11 modelos: três GBDTs, sete redes e um foundation model, o TabPFN. Em julho de 2026 o elenco ganhou três: TabFM, KAN e TabKAN. O corte segue a ordem de entrada no estudo, não o ano de publicação nem a família. O fechamento tem um custo declarado: TabICLv2 e TabPFN-3 já existiam e não foram considerados, e isso é limitação do elenco. *Âncora: cap. 3, seções 3.7 e 3.9; cap. 2, seção 2.7; a data de 13/07/2026 está no relatório estendido.*
- **(A06)** Por que manter duas grades, e não só a de 14? **R:** Porque o rank médio depende de quem está na comparação. O TabPFN tem rank binário 3,2 entre 11 modelos e 4,2 entre 14, e a diferença crítica do teste vai de 4,77 para 6,27. As duas grades respondem a perguntas diferentes: o empate é medido no núcleo, e a virada aparece na grade completa. O núcleo é a grade original inteira, não um subconjunto escolhido depois de ver os resultados, e a grade de 14 é reportada por inteiro. *Âncora: cap. 4, abertura e seções 4.1 e 4.4.*
- **(A01)** Por que não há floresta aleatória nem regressão linear ou logística no elenco? **R:** A pergunta do trabalho é se "gradient boosting sempre vence" ainda vale; por isso a referência forte é o próprio boosting, e os desafiantes são as redes e os foundation models. A dissertação não justifica a ausência de pisos simples: é um recorte que eu assumo como limitação. Sem um piso linear, eu não sei dizer quanto de cada dataset um modelo simples já resolveria. A floresta aparece só na destilação, na versão de quantis, a QRF, como linha de base sem professor. *Âncora: cap. 3, seção 3.3; cap. 2, seções 2.2 e 2.4; cap. 6 (experimento E1); a justificativa da ausência não é discutida na dissertação.*
- **(G03)** Os 14 modelos rodam nos 18 datasets? **R:** Doze rodam nos 18. Os dois foundation models rodam em 17: ficam fora do helena, que tem 100 classes, acima do limite de 10 das versões usadas. Por isso são 250 células medidas de 252. O mecanismo desse limite eu explico na cena 5. *Âncora: cap. 4, abertura; cap. 3, seções 3.3 e 3.9; Apêndice A.*
### [Cuidado]
- Não diga "a extensão são os modelos de 2026". Diga "o corte é pela ordem de entrada no estudo": a KAN é de 2024, e o TabPFN, foundation model, está no núcleo.
- Não diga "o GBDT é a linha de base simples". Diga "a linha de base forte"; o trabalho não mediu um piso linear.
- Os dois foundation models são o TabPFN 2.5 e o TabFM 1.0.1. O TabICL só aparece na literatura.

## c2 · c2-impl · R
### [Tela]
"Cinco modelos foram implementados neste trabalho. MLP e FT-Transformer: implementações próprias · SAINT, STab e TabKAN: reimplementados dos artigos · um resultado fraco de um modelo reimplementado confunde método e implementação · checagem: TabKAN com AUC 0,914 em adult, contra 0,905 dos autores na mesma variante (ChebyKAN)", com a etiqueta [1.7]. A última parte, da checagem, é texto novo.
### [Fala]
Uma ressalva de origem. Cinco dos 14 modelos têm código escrito neste trabalho: o MLP e o FT-Transformer são implementações próprias, e o SAINT, o STab e o TabKAN foram reimplementados a partir dos artigos. A consequência: quando um modelo reimplementado vai mal, eu não separo o método do meu código. O que reduz o risco é uma checagem contra número publicado: o TabKAN reimplementado chega a AUC, a área sob a curva ROC, de 0,914 no adult, compatível com os 0,905 que os autores reportam para a mesma variante, a ChebyKAN. Essa ressalva volta na cena 4, com o resultado da KAN.
### [Se perguntarem]
- **(A07)** Como você garante que um resultado fraco não é erro de código? **R:** Não garanto por completo, e o texto diz isso. O que eu fiz foi reduzir o risco. Primeiro, a checagem do TabKAN no adult contra o número dos autores. Segundo, os desvios do TabKAN e da KAN são declarados: a KAN usa o efficient-kan com normalização e grade de menos 2 a 2, sem refinamento da grade, e as duas treinam com AdamW em mini-lotes, não com L-BFGS. Terceiro, todas as redes passam pelo mesmo regime de treino. O que não fiz foi reproduzir, modelo a modelo, as tabelas dos artigos originais. *Âncora: cap. 3, seções 3.3, 3.4 e 3.9.*
- **(A07)** As conclusões centrais dependem desses cinco modelos? **R:** Os modelos do topo usam pacotes oficiais: TabFM, TabPFN, os três GBDTs, o RealMLP e o TabM. A minha leitura, que é inferência e não frase da dissertação, é que a ressalva pesa menos no topo e mais na parte de baixo do ranking, onde estão a KAN e o TabKAN. *Âncora: cap. 3, seção 3.3 (tabela de modelos e proveniência); a leitura "pesa menos no topo" é inferência.*
- **(A07)** Há desvios em relação aos artigos que a dissertação não declara? **R:** Os três que eu conhecia, a dissertação declara. O FT-Transformer e o TabM recebem as categorias em one-hot, como entradas contínuas, sem os embeddings categóricos nativos. O SAINT roda na variante supervisionada, sem o pré-treino contrastivo. O STab faz a média de 8 passagens durante a busca de hiperparâmetros e de 64 na avaliação. *Âncora: cap. 3, seções 3.3 e 3.5; código em src/models/ft_transformer.py, src/models/saint_model.py e src/tuning/tuner.py.*
- **(N10)** O artigo do SAINT tem pré-treino contrastivo no título. A sua reimplementação inclui essa etapa? **R:** Não inclui. A minha reimplementação tem a arquitetura do SAINT, com atenção entre colunas e entre linhas do lote, treinada de forma supervisionada, no mesmo regime das outras redes. O que eu medi foi a arquitetura sob o meu protocolo, não o método completo do artigo. A dissertação declara esse desvio: o SAINT roda na variante supervisionada, sem o pré-treino contrastivo. No ranking, o SAINT fica no grupo não separado do topo na binária, então nenhuma conclusão central depende disso. *Âncora: cap. 3, seção 3.3; código em src/models/saint_model.py.*
### [Cuidado]
- Não diga "validei todas as implementações". Diga "uma checagem contra número publicado, desvios declarados e regime de treino comum".
- Não diga "checagens", no plural, como se fossem várias: o texto dá um único exemplo, o do TabKAN no adult.
- O 0,905 é o número da Tabela 2 do artigo do TabKAN para a variante ChebyKAN, a mesma reimplementada aqui; a dissertação o cita assim. Diga "segundo os autores".

## c2 · c2-fecho · P
### [Tela]
"A terceira família funciona de outro jeito. Antes, é preciso saber comparar." e, embaixo, "o que fica desta cena: três famílias, 14 modelos, e o corte núcleo/extensão". Legenda: a terceira família, a dos foundation models, ganha uma cena própria; antes, é preciso saber comparar.
### [Fala]
A terceira família, a dos foundation models, não treina na tabela como as outras; fica para a cena 5. Saber o que cada máquina calcula não diz qual é melhor. Isso pede medir sem se enganar: é a próxima cena.
### [Se perguntarem]
- **(G04)** Depois de tudo isso: as árvores são mesmo melhores em tabelas? **R:** O que eu mostrei nesta cena é como cada máquina funciona e a explicação usual para as árvores irem bem. O que eu medi é outra coisa, e vem nas próximas cenas. No núcleo de 11, o topo da classificação binária é um empate estatístico. Na grade de 14, o TabFM tem o melhor rank médio nas três tarefas e é o melhor modelo em 13 de 18 datasets, sem separação confirmada pelos testes. *Âncora: cap. 4, seções 4.1 e 4.4.*
### [Cuidado]
- Não diga "os foundation models não treinam". Diga "não ajustam pesos na tabela nova; o treino deles foi feito antes, no pré-treino". O detalhe é da cena 5.

---

# Cena 3: Comparar sem se enganar

> Tempo do caminho principal: 3,9 min · 8 paradas principais · 11 de reserva
> Ideia da cena em uma frase: antes de mostrar qualquer resultado, eu mostro a régua (métrica, dados, cofre, orçamento de busca e testes) e digo o que ela não consegue enxergar.
> De onde venho e para onde vou: a cena 2 apresentou as máquinas; esta cena define como elas são comparadas, e a cena 4 aplica a régua ao núcleo de 11 modelos e encontra o empate.

## c3 · c3-cap · L1 · P
### [Tela]
Cartela da cena: "CENA 3 · Comparar sem se enganar · Como medir 14 modelos sem que a medição minta?"
### [Fala]
Preciso mostrar a régua, porque uma comparação mal feita produz um vencedor que não existe. Se eu escolho a configuração de um modelo e meço nos mesmos dados, o número sai otimista. A pergunta desta cena: como medir catorze modelos sem que a medição minta? Começo pela métrica.
## c3 · c3-metricas · L1 · P
### [Tela]
"Uma métrica primária por tarefa, todas livres de limiar": binária, ROC-AUC (a chance de um positivo sorteado pontuar acima de um negativo); multiclasse, log-loss (pune erro e confiança mal calibrada); regressão, RMSE, na unidade do alvo.
### [Fala]
Um classificador devolve uma nota, e um limiar, que pertence à aplicação e não ao modelo, a transforma em decisão. Por isso cada tarefa tem uma métrica primária livre de limiar. Na binária, a ROC-AUC: a chance de um positivo sorteado receber nota maior que um negativo sorteado. Na multiclasse, a log-loss, que pune o erro e a confiança mal calibrada. Na regressão, o RMSE, a raiz do erro quadrático médio. Agora, os dados.
### [Se perguntarem]
- **(A08)** Por que ROC-AUC, log-loss e RMSE? Por que não F1, MAE ou acurácia balanceada como métrica primária? **R:** Eu queria comparar modelos, não pontos de operação. F1, precisão, recall e acurácia balanceada dependem de um limiar, e o limiar pertence à aplicação, ao custo de cada erro. Por isso a métrica primária de cada tarefa é livre de limiar e sensível à qualidade das probabilidades. As outras, como KS, F1, MAE e R², são calculadas e reportadas como secundárias, mas não ordenam modelos. Sobre a PR-AUC, a dissertação não discute; minha leitura é que ela seria utilizável, e fica como alternativa não testada. *Âncora: cap. 3, seção 3.6; cap. 2, seção 2.1.*
- **(A09)** A AUC ignora calibração e a log-loss pune calibração ruim. Se a métrica mudasse, as conclusões mudariam? **R:** A AUC só olha a ordem das notas; a log-loss olha o valor da probabilidade. O que a dissertação reporta é que o KS dá a mesma ordem no topo que a AUC, e que MAE e R² preservam os dois primeiros lugares na regressão. Além disso, refiz a conta com a log-loss nos dez binários, e esse recálculo não está na dissertação: o topo não muda, com TabPFN, XGBoost e CatBoost no núcleo, e TabFM, TabPFN e XGBoost na grade de 14. A correlação entre as duas ordenações é 0,85 no núcleo e 0,95 na grade completa; o que mexe é o meio da tabela. O empate bayesiano não foi refeito em log-loss, porque a faixa de equivalência é definida em AUC. *Âncora: cap. 4, seção 4.4 (KS, MAE e R²); recálculo sobre `results/aggregated/test_results.csv`, fora da dissertação.*
- **(N11)** Por que a métrica primária muda de AUC na binária para log-loss na multiclasse? Não seria mais coerente usar a mesma? **R:** A AUC é definida para duas classes. Para estendê-la a várias é preciso escolher um esquema de agregação, e cada escolha dá um número diferente. A log-loss é uma só fórmula para qualquer número de classes, até as cem do helena, e é uma regra de pontuação própria, isto é, a melhor nota esperada vem de reportar a probabilidade verdadeira. O custo é que a binária mede ordenação e a multiclasse mede probabilidade. Como eu nunca comparo valores entre tarefas, só postos dentro de cada dataset, isso não contamina os testes. *Âncora: cap. 3, seção 3.6; relatório estendido (outras regras próprias).*
### [Cuidado]
- Não diga "as conclusões não dependem da métrica". Diga "o topo do ranking não muda com a log-loss, num recálculo que não está na dissertação; o empate bayesiano só foi medido em AUC".
- Não diga "a log-loss é a única regra própria para várias classes". Diga "é uma regra própria que vale para qualquer número de classes, e é a convenção da área".

## c3 · c3-acc · L1 · R
### [Tela]
"Por que não acurácia de classificação?" No amazon_employee, só 5,8% dos pedidos são negados. O XGBoost chega a 94,3% de acurácia detectando só 3,2% dos que deveria negar.
### [Fala]
Por que não usar a acurácia, a fração de acertos? Porque sob desbalanceamento ela mede a prevalência, não o modelo. No amazon_employee, um dataset de pedidos de acesso, só 5,8% dos pedidos são negados. Quem aprova tudo já acerta cerca de 94%. O XGBoost chega a 94,3% de acurácia detectando só 3,2% dos pedidos que deveria negar. O número parece ótimo, e o modelo quase não faz o trabalho. Por isso a acurácia fica como métrica secundária. Volto aos dados.
### [Se perguntarem]
- **(A08)** Então por que não F1 ou acurácia balanceada, que corrigem esse problema? **R:** Porque as duas dependem de um limiar de decisão, e o limiar pertence à aplicação. Neste benchmark elas não ordenam modelos. Eu as examino no limiar padrão de 0,5 só para XGBoost, TabPFN e TabFM, na análise por instância, que aparece mais adiante. O limite que eu declaro é de construto: qualquer métrica escalar comprime o que um operador pesa. *Âncora: cap. 3, seções 3.6 e 3.9; cap. 4, seção 4.5.*

## c3 · c3-datasets · L1 · P
### [Tela]
"Os 18 datasets": 10 binária, 3 multiclasse, 5 regressão; de cerca de mil (credit_g) a 581.000 (covertype) amostras; teto de 100.000 antes de qualquer partição. Legenda: árvores com codificação ordinal; redes com one-hot até 50 categorias.
### [Fala]
São dezoito datasets públicos do OpenML, um repositório aberto: dez de classificação binária, três de multiclasse e cinco de regressão. Os três maiores foram subamostrados para cem mil antes de qualquer partição, por viabilidade numa única placa de vídeo; por isso falo de tabelas pequenas e médias. Agora, separar o teste.
### [Se perguntarem]
- **(A11)** Por que um teto de 100.000 linhas? O que se perde com isso? **R:** Três datasets passam de cem mil linhas: covertype, year_prediction e give_me_some_credit. Eu os subamostrei antes de qualquer partição, de forma estratificada na classificação. O motivo é viabilidade: cada célula envolve dezenas de treinos, e tudo roda numa única placa de 16 gigabytes. O preço é de escopo: não posso afirmar nada sobre milhões de linhas. No covertype, por exemplo, a vitória do TabFM vale nesse regime, e o que os modelos ajustados alcançariam no dataset inteiro não foi medido. *Âncora: cap. 3, seções 3.2 e 3.9; cap. 4, seção 4.4.*
- **(A12)** Codificação ordinal para as árvores e one-hot até 50 categorias para as redes: isso é justo? E os foundation models, o que recebem? **R:** A regra foi dar a cada família a entrada no formato que a literatura dela prescreve, ajustando o pré-processador só no treino de cada dobra. Ordinal quer dizer que cada categoria vira um inteiro; one-hot, que cada categoria vira uma coluna de zero ou um. As redes têm teto de 50 por coluna: as 49 mais frequentes e um balde para o resto. Sem o teto, o amazon_employee teria mais de onze mil colunas. Os foundation models recebem codificação ordinal e normalizam por dentro. É justo no sentido de seguir a convenção de cada família; não é neutro. O efeito do teto sobre as redes é explicação candidata, não causa testada. *Âncora: cap. 3, seções 3.5 e 3.9; cap. 4, seção 4.1.*
- **(N09)** O FT-Transformer e o TabM têm embeddings próprios para variáveis categóricas. Você os usou? **R:** Não. Todas as redes recebem a mesma entrada, com categorias já em one-hot, e as duas arquiteturas tratam essas colunas como numéricas. Isso manteve o pré-processamento uniforme entre as redes, mas pode ter custado desempenho em datasets mistos. A dissertação declara o one-hot, mas não discute o efeito de deixar os embeddings nativos desligados; é um limite, e o efeito não foi medido. *Âncora: cap. 3, seção 3.5; código em `src/models/ft_transformer.py` e `src/models/tabm_model.py`; efeito não discutido na dissertação.*
- **(A10)** Um dos cinco de regressão é o california_housing com alvo binarizado. Por que ele está aí? **R:** Foi um erro de identidade que eu mesmo achei numa auditoria, em 19 de outubro de 2026: a variante carregada tem o alvo zero ou um, acima ou abaixo da mediana. Todos os modelos competiram na mesma tarefa, então os postos valem. Não removi o dataset porque a população da destilação estava pré-registrada, e todo resultado principal de lá traz a versão sem ele. Tenho uma tela de reserva com a conta. *Âncora: cap. 3, seção 3.2 (nota de identidade); `docs/errata-datasets-core-regressao.md`.*
### [Cuidado]
- Não diga "o pré-processamento foi neutro" nem "igual para todos". Diga "cada família recebeu o formato da sua literatura; o efeito do teto de 50 é explicação candidata, não testada".
- Não diga "dezoito datasets representam os problemas tabulares". Diga "os critérios de escolha e o limite de validade externa estão declarados".

## c3 · c3-r-brier · L1 · R · NOVA
### [Tela]
"california: por que RMSE é raiz do Brier". Fórmula: RMSE² = média de (p̂ − y)² = escore de Brier, quando y ∈ {0, 1}. Duas linhas: a variante usada tem alvo binarizado na mediana (errata de 19/10/2026); os postos valem, e as leituras distribucionais trazem a sensibilidade sem ele.
### [Fala]
Um dos cinco datasets de regressão pede uma nota. Numa auditoria, em 19 de outubro de 2026, eu achei que a variante do california_housing que carreguei tem o alvo binarizado na mediana: zero ou um. Com esse alvo, a previsão de um regressor é uma estimativa de probabilidade, e o erro quadrático médio dela é o escore de Brier, a medida de erro de uma probabilidade. O RMSE é a raiz dele. Todos os modelos fizeram a mesma tarefa, então os postos valem. Para leituras distribucionais o alvo é degenerado, e os resultados principais da destilação trazem a versão sem ele. Sigo para a figura dos dados.
### [Se perguntarem]
- **(A10)** O que significa dizer que "o RMSE ali é a raiz do escore de Brier"? É uma aproximação? **R:** Não é aproximação, é a mesma fórmula. O escore de Brier é a média de probabilidade prevista menos resultado, ao quadrado, com o resultado valendo zero ou um. O erro quadrático médio de um regressor nesse alvo tem o mesmo somatório. E ler a previsão como probabilidade é legítimo: quem minimiza erro quadrático estima a média do alvo, e a média de um alvo zero ou um é a probabilidade de ser um. Uma ressalva técnica: o regressor não é obrigado a ficar entre zero e um, e de 24 a 41% das previsões ficam fora desse intervalo; cortando em zero e um, a diferença no RMSE só aparece na quarta casa do XGBoost (0,2633 contra 0,2637), no hold-out da análise por instância. Para dar escala: prever sempre 0,5 daria RMSE de 0,5; o TabFM tem 0,2346, o TabPFN 0,2570 e o XGBoost 0,2637. *Âncora: cap. 3, seção 3.2 (nota de identidade); cap. 4, seção 4.4; RMSE em `results/aggregated/test_results.csv`; fração fora de [0, 1] e RMSE com corte em `results/complementarity/california_brier_check.csv`.*
- **(A10)** Por que não removeu o dataset, ou não rodou de novo com o california de regressão verdadeiro? **R:** Porque a população de vinte datasets da destilação estava pré-registrada, e tirar um depois de ver os resultados seria curadoria pós-hoc. Em troca, a natureza do dataset está declarada e todo resultado principal traz a sensibilidade sem ele. Reexecutar com o california contínuo também seria mudar a população depois dos resultados; fica registrado como extensão possível. *Âncora: cap. 3, seção 3.2; `docs/errata-datasets-core-regressao.md`.*
- **(A10)** E o que muda quando ele sai? **R:** Na destilação, a retenção vai de 16 em 20 para 15 em 19 datasets, e o teste de sinal continua abaixo de 5%, com p de 0,010. Um instrumento suplementar, o Wilcoxon unilateral, vai de 0,045 para 0,067 e perde o corte de 5%; eu digo isso. No benchmark, os postos de regressão ficam TabFM 1,25 e TabPFN 3,25, com os líderes iguais. *Âncora: cap. 6, seção 6.2; `docs/errata-datasets-core-regressao.md` (tabela de sensibilidade).*
### [Cuidado]
- Não diga "a sensibilidade existe porque o RMSE é a raiz do Brier". Diga "os postos valem; a sensibilidade existe porque, para leituras distribucionais, um alvo zero ou um é degenerado".
- Não cite valores de escore de Brier por modelo: o banco os calculou de arquivos não versionados. Use os RMSE, que estão no artefato versionado.

## c3 · c3-paisagem · L1 · R
### [Tela]
A figura da dissertação: os 18 datasets no plano amostras × atributos, em escalas logarítmicas, nos tamanhos originais, antes do teto de 100.000.
### [Fala]
Esta é a figura da dissertação com os dezoito datasets: o número de amostras contra o número de atributos, as duas escalas logarítmicas. Os tamanhos são os originais, antes do teto de cem mil. Os três maiores, covertype, year_prediction e give_me_some_credit, são os que foram subamostrados. A escolha buscou cobrir os três tipos de tarefa, tamanhos diferentes, atributos numéricos, mistos e categóricos, e desbalanceamento de 1 para 1 até cerca de 16 para 1 nas binárias, e de 103 para 1 no covertype. Com a amostra descrita, volto ao protocolo.
### [Se perguntarem]
- **(A11)** Os foundation models não têm um limite de linhas próprio? Como ele conversa com o teto de 100 mil? **R:** Têm. O contexto de cada membro é limitado a 50 mil linhas. O teto de cem mil foi fixado antes de os foundation models entrarem e é idêntico para todos os modelos. E o que as curvas de aprendizado mostram é sobre o intervalo medido: da metade do pool até o pool inteiro, a melhora mediana é de 1,2%, com máximo de 5,1%. Isso não diz o que aconteceria com quinhentas mil linhas. *Âncora: cap. 3, seções 3.2, 3.3 e 3.4.*

## c3 · c3-cofre · L1 · P
### [Tela]
Barra dividida em pool (80%) e cofre (20%): "20% · semente 42 · o cofre abre uma vez, e é só ali que se mede".
### [Fala]
Contra o otimismo de medir onde se escolheu, uso o hold-out, a amostra retida, que chamo de cofre: 20% de cada dataset, separados antes de tudo. Nos outros 80% acontece toda a busca, e nenhuma etapa de seleção vê o cofre. Ele abre uma vez, e todo número que reporto sai dali. É uma partição só por dataset, limite declarado. Agora, como comparar.
### [Se perguntarem]
- **(A13)** Um único hold-out com semente 42: e a variância da partição? Há intervalo de confiança por dataset? **R:** Há uma partição só por dataset, e isso é uma limitação declarada. Eu medi quanto pesa nos dois extremos de tamanho: no adult, com 9.769 linhas de teste, o intervalo de 95% da AUC por bootstrap tem meia-largura de 0,005; no credit_g, com 200 linhas, sobe para 0,073. Por isso nenhuma conclusão se apoia num dataset isolado: a inferência agrega os datasets por postos. Esse intervalo mede a incerteza das linhas de teste, não a de sortear outra partição; isso eu não medi. *Âncora: cap. 3, seção 3.9 (limitação 3).*
- **(A13)** Para que servem, então, as cinco dobras externas? **R:** Elas reavaliam o modelo com os hiperparâmetros já fixados e servem para ver estabilidade entre dobras. Têm papéis internos, e nenhum número de desempenho reportado vem delas. *Âncora: cap. 3, seção 3.4.*
- **(N12)** Por que 80:20 e não 70:30 ou 90:10? **R:** A fração de teste disputa dados com o treino. Vinte por cento dão precisão de métrica razoável nos datasets médios e grandes. Do lado do treino, as curvas de aprendizado mostram que, perto do corte, a métrica já está quase plana: da metade do pool até o pool inteiro, a melhora mediana é de 1,2%, com máximo de 5,1%. Mas ela ainda sobe para as redes que precisam de mais dados, e tirar mais treino penalizaria uma família. A proporção foi fixada antes de qualquer resultado e é a mesma para os 14 modelos. *Âncora: cap. 3, seção 3.4.*
- **(A14)** Por que o hold-out prévio protege do otimismo? **R:** O otimismo nasce de selecionar e medir nos mesmos dados: eu escolho o que deu certo ali, e parte da nota é sorte da escolha. O cofre não participa de nenhuma escolha, nem de hiperparâmetros, nem de parada antecipada, nem de pré-processamento. Então a medição do modelo final não carrega esse viés. O que o cofre não protege é o vazamento no pré-treino dos foundation models, que é outra limitação declarada e volta na cena deles. *Âncora: cap. 3, seções 3.4 e 3.9 (limitações 1 e 7).*
### [Cuidado]
- Não diga "o hold-out elimina a variância". Diga "elimina o vazamento da seleção; a variância da partição fica, e é declarada".
- Não diga "os intervalos de confiança foram calculados para todos os modelos e datasets". Diga "os dois valores são exemplos dos extremos de tamanho, medidos com o XGBoost".

## c3 · c3-naoaninhada · L1 · R
### [Tela]
"Não é validação cruzada aninhada. As 5 dobras externas reavaliam com hiperparâmetros já fixados; são papéis internos, e nenhum número de desempenho reportado vem delas."
### [Fala]
Um detalhe que eu prefiro dizer antes que perguntem. Hiperparâmetros são as configurações escolhidas antes do treino, e dobras são fatias do pool. Validação cruzada aninhada é refazer a busca de hiperparâmetros dentro de cada dobra de teste. Eu não fiz isso. A busca roda uma vez, em três dobras internas, sobre o pool inteiro. Depois, cinco dobras externas reavaliam com os hiperparâmetros já fixados. Como a seleção viu esses dados, as métricas dessas dobras são otimistas, e nenhum número reportado vem delas. Quem protege a medição é o cofre. A figura seguinte mostra tudo num quadro.
### [Se perguntarem]
- **(A14)** O que é validação cruzada aninhada, e por que você não usou? **R:** Na aninhada há dois laços: o de fora separa dados de teste, e a busca inteira é refeita dentro de cada dobra de fora. O que se mede é o procedimento "buscar e treinar". Eu não usei, e a dissertação registra o custo dessa escolha: aninhar com cinco dobras externas multiplicaria a busca por cinco, e a busca mediana de uma célula do STab já leva 14.622 segundos. O que a aninhada daria e o cofre não dá são várias estimativas por dataset, isto é, alguma medida de variância. *Âncora: cap. 3, seções 3.4 e 3.9 (limitação 1); cap. 4, seção 4.2 (tempo de busca).*
### [Cuidado]
- Não diga "usei validação cruzada aninhada" nem "5×3 aninhada". Diga "busca única em 3 dobras internas, reavaliação em 5 dobras externas com hiperparâmetros fixos, medição no cofre".
- Não diga "não aninhei porque era caro" como se o custo fosse a única razão. Diga "a dissertação registra o custo: aninhar multiplicaria a busca por cinco".

## c3 · c3-proto · L1 · R
### [Tela]
A figura da dissertação: do dataset ao número reportado; o hold-out fica fora de toda seleção.
### [Fala]
Este é o protocolo num quadro só, na figura da dissertação. Leio na ordem. Primeiro, a partição com semente 42 separa o cofre. Depois, no pool, a busca interna escolhe os hiperparâmetros. Em seguida vem a reavaliação nas dobras externas, que só informa estabilidade. Por fim, uma única medição no cofre, que é o número reportado. O ponto a guardar é que o cofre fica fora de toda seleção. Falta dizer quanto de busca cada modelo recebeu.
### [Se perguntarem]
- **(A14)** As métricas das dobras externas aparecem em algum lugar? **R:** Não como resultado de desempenho. Elas são otimistas, porque a seleção de hiperparâmetros viu esses mesmos dados, e a parada antecipada usa a própria dobra em avaliação (nas redes e também nos GBDTs, como a dissertação declara). Servem para a variabilidade por dobra, que está no relatório estendido, e para bandas em gráficos. *Âncora: cap. 3, seção 3.4; relatório estendido (variabilidade por dobra).*

## c3 · c3-r-r2 · L1 · R · NOVA
### [Tela]
"R², RMSE e por que um ordena e o outro não": R² = 1 − erro quadrático médio ÷ variância do alvo; no teste pode ficar negativo (pior que a média) · na tese, R² e MAE são secundários · primária: RMSE, na unidade do alvo · no mesmo teste, R² e RMSE dão a mesma ordem · para distribuições, o CRPS (cena 9).
### [Fala]
Se perguntarem pelo R²: ele mede a fração da variância do alvo que o modelo explica, comparado a prever sempre a média. Um é perfeito; zero é igual à média; no teste ele pode ficar negativo, quando o modelo é pior que prever a média. Na tese ele é secundário: reportado, mas não ordena modelos. Quem ordena é o RMSE, o erro na unidade do alvo. No mesmo conjunto de teste os dois dão a mesma ordem, então nada se perde. E nenhum dos dois vê a incerteza: para isso, o CRPS, na cena 9.
### [Se perguntarem]
- **(F16)** Por que não usar o R² como métrica principal? **R:** A dissertação não discute o R²: só o coloca como secundário, junto com o MAE. A minha leitura, que é aritmética e não está escrita na tese: no mesmo teste, a variância do alvo é igual para todos os modelos, então R² e RMSE ordenam do mesmo jeito; o RMSE tem a vantagem de estar na unidade do alvo. *Âncora: cap. 2, seção 2.1; cap. 3, seção 3.6; o argumento da mesma ordem é inferência.*
- **(F16)** E por que CRPS na destilação? **R:** Porque dois modelos com o mesmo erro pontual podem diferir muito na qualidade da incerteza, e métricas pontuais, R² ou RMSE, não veem isso. O CRPS avalia a distribuição inteira e, quando ela vira um ponto, reduz-se ao erro absoluto. *Âncora: cap. 2, seção 2.4.*
### [Cuidado]
- Não diga que a dissertação rejeita o R². Diga "é secundário; ordena igual ao RMSE no mesmo teste".

## c3 · c3-busca · L1 · R
### [Tela]
"Ajuste com orçamento declarado": 100 tentativas por GBDT, 25 por rede, 0 para os foundation models (zero-shot). Assimetria declarada: premissa de desenho de ∼4× por tentativa; medido, 26 a 57×, conforme a mediana tomada. Texto novo: em configurações testadas, 100 contra 25 favorece os GBDTs; em tempo de busca, o viés residual favorece o deep learning, que mesmo assim não vence.
### [Fala]
O ajuste tem orçamento declarado. Uma tentativa é uma configuração de hiperparâmetros avaliada nas três dobras internas. Cada GBDT, o gradient boosting de árvores, teve cem tentativas; cada rede, vinte e cinco; os foundation models, zero, porque usá-los sem ajuste é a alegação em teste. A premissa era que uma tentativa de rede custaria cerca de quatro vezes a de um GBDT. O medido foi de 26 a 57 vezes, conforme a mediana tomada. Então, em configurações testadas, a assimetria favorece os GBDTs; em tempo de busca, favorece as redes, que mesmo assim não vencem. É paridade imperfeita, medida e declarada. Passo aos testes.
### [Se perguntarem]
- **(A15)** Optuna, TPE e MedianPruner: o que é cada um, em uma frase? **R:** Optuna é a biblioteca que conduz a busca: propõe uma configuração, eu treino e devolvo a nota, e ela propõe a próxima. TPE, o estimador de Parzen em árvore, é o método que ela usa para propor: olha as tentativas anteriores, separa as boas das ruins e sorteia perto das boas. MedianPruner interrompe cedo a tentativa que vai mal: se a nota parcial está pior que a mediana das anteriores no mesmo ponto, ela é cortada. A definição do TPE é contexto da literatura, não resultado meu. *Âncora: cap. 3, seção 3.4; contexto: Akiba et al. (2019).*
- **(A16)** Cem contra 25 tentativas, premissa de 4 vezes e medido de 26 a 57: o viés favorece quem? E os foundation models, com zero ajuste? **R:** São dois eixos. Em número de configurações, favorece os GBDTs. Em tempo de máquina, favorece as redes: na mediana entre conjuntos, o tempo total de busca delas ficou de 1,1 a 140 vezes acima, conforme o par de modelos. A lógica do desenho era que cem tentativas baratas e 25 quatro vezes mais caras igualariam o tempo; não igualaram. O que posso afirmar é que, mesmo com mais tempo de busca, nenhuma rede passou o melhor GBDT na colocação média da classificação binária. O que não posso afirmar é que não ganhariam posições com cem tentativas. Os foundation models entram em desvantagem de ajuste por dataset, de propósito, e com um risco residual declarado no pré-treino. *Âncora: cap. 3, seções 3.3, 3.4 e 3.9 (limitações 2 e 7); cap. 4, abertura.*
- **(N13)** Por que de 26 a 57 vezes? Como foi calculado o custo por tentativa? **R:** Depende de como se agrega, e a dissertação dá as duas contas. Divido o tempo de busca de cada célula pelo orçamento nominal, tiro a mediana por modelo, depois a mediana dos nove modelos de rede e a dos três GBDTs: 89,7 segundos contra 1,6, que dá cerca de 57. Com a mediana sobre todas as células de uma vez, a razão cai para cerca de 26. A afirmação que não depende da agregação: mais de uma ordem de grandeza, muito acima da premissa de 4 vezes. *Âncora: cap. 3, seção 3.4; `results/aggregated/test_results.csv`.*
- **(N14)** O espaço de busca foi bem dimensionado? Algum hiperparâmetro bateu no limite? **R:** Alguns bateram, e está declarado. O exemplo do texto é o número de árvores: o teto era 2.000, e em alguns datasets o valor escolhido ficou perto dele. Quando a busca encosta na borda, o ótimo pode estar fora do espaço. Nesse exemplo o prejudicado seria um GBDT. Quantas células encostam na borda eu não contei. *Âncora: cap. 3, seção 3.4; Apêndice A (espaços de busca).*
- **(N15)** Todas as redes tiveram 25 tentativas em todos os datasets? **R:** Há uma exceção declarada. No adult, os sete modelos de rede da primeira fase foram ajustados com cem tentativas, porque esse dataset serviu de âncora de validação do protocolo. A KAN e o TabKAN, que entraram depois, tiveram 25 também ali. O adult foi excluído dos agregados de custo de ajuste, e mesmo com cem tentativas essas redes não superam os GBDTs nele. *Âncora: cap. 3, seções 3.4 e 3.9 (limitação 2).*
### [Cuidado]
- Não diga "o orçamento foi justo" nem "o viés favorece as redes" sem completar. Diga "em tempo de busca, o viés residual favorece as redes; em configurações testadas, favorece os GBDTs".
- Não diga "exatamente 57 vezes". Diga "mais de uma ordem de grandeza, de 26 a 57 vezes, conforme a mediana tomada".
- Não diga "com orçamento igual o resultado seria o mesmo". Isso não foi medido.

## c3 · c3-r-pvalor · L1 · R · NOVA
### [Tela]
"Hipótese nula e p-valor, do zero": nula = finge-se que não há diferença · p-valor = supondo certos a nula e o modelo do teste, a chance de algo tão ou mais extremo que o observado · ilustração: 16 caras em 20 lances de moeda justa, p ≈ 0,006 · p pequeno = dados pouco compatíveis com a nula; não é a probabilidade de a hipótese ser verdadeira · contexto: Wasserstein e Lazar (2016).
### [Fala]
Antes dos testes, duas definições. A hipótese nula é um mundo de referência em que não há diferença nenhuma. O p-valor é a chance, nesse mundo e com o modelo do teste, de ver um resultado tão ou mais extremo que o meu. Num exemplo inventado: uma moeda justa dar 16 caras em 20 lances tem chance de cerca de 0,006. É pouco compatível com moeda justa. O p não é a probabilidade de a hipótese ser verdadeira.
### [Se perguntarem]
- **(F08)** De onde vem o 0,006 da moeda? **R:** Da binomial: há 6.196 sequências com 16 ou mais caras entre as 1.048.576 possíveis em 20 lances, cerca de 0,006. É a mesma conta do teste de sinal da destilação, antes do ajuste sequencial. *Âncora: cap. 6, seção 6.4 (p = 0,006 de um estágio).*
- **(F07)** Qual é a nula de cada teste? **R:** No Friedman, que os ranks médios diferem só por acaso; no Wilcoxon e no sinal, que cada diferença por dataset tem a mesma chance de ser positiva ou negativa. *Âncora: cap. 2, seção 2.5.*
- **(F08)** O que diz a literatura sobre o uso do p-valor? **R:** Isto é contexto da literatura, não resultado da dissertação: a declaração da Associação Americana de Estatística, de Wasserstein e Lazar, em 2016, diz que o p indica quão incompatíveis os dados são com um modelo, que não é a probabilidade de a hipótese ser verdadeira, que decisões não devem depender só de cruzar um limiar e que, sozinho, é medida fraca de evidência. *Âncora: contexto, Wasserstein e Lazar (2016).*
### [Cuidado]
- Não diga "p de 0,006 quer dizer 99,4% de chance de o efeito ser real".

## c3 · c3-r-naoprova · L1 · R · NOVA
### [Tela]
"O que um p pequeno não prova, e um p grande também não": não prova que o efeito é grande · nem que vale fora da amostra, nem a causa · tamanho de efeito: d de Cohen pareado · p grande não prova igualdade · por isso a equivalência vem do teste bayesiano com ROPE.
### [Fala]
Um p pequeno diz que há diferença, não quanto, nem por quê, nem que vale fora destes dados. Para o tamanho, uso o d de Cohen pareado: a diferença média por dataset dividida pela variação dela. E um p grande não prova igualdade: com poucos datasets, não rejeitar pode ser só falta de poder, e não distingue isso de um efeito nulo. Por isso, para afirmar empate, uso o teste bayesiano com uma faixa de equivalência declarada.
### [Se perguntarem]
- **(F09)** Onde o tamanho de efeito aparece na tese? **R:** No benchmark, d = 0,68 do TabFM contra o XGBoost, contra 0,28 do TabPFN no núcleo. Na destilação, o tamanho é a retenção mediana, de 12 a 19%, e o ganho mediano de CRPS, de 1,4 a 2,8%; e a cobertura do aluno fica fora da faixa em 10 de 20. *Âncora: cap. 2, seção 2.5; cap. 4, seções 4.1 e 4.4; cap. 6, seção 6.4.*
- **(F10)** Dê um exemplo da tese em que um p não prova o que parece. **R:** Dois. O p ≈ 0,019 da destilação diz que o aluno vence o controle com frequência acima do acaso, mas não que o ganho é grande: é pequeno. E o Wilcoxon com Holm sem rejeição no benchmark não prova empate: com 10 datasets ele não tinha como rejeitar. *Âncora: cap. 6, seção 6.2; cap. 3, seção 3.7.*
### [Cuidado]
- Não diga "não deu significativo, então são iguais".

## c3 · c3-friedman · L1 · P
### [Tela]
"Métricas não se comparam entre datasets. Posições, sim." Fórmula do χ² de Friedman, com N (datasets), k (modelos) e R_j (rank médio do modelo j). "O teste de Friedman pergunta se as diferenças entre os ranks médios são acaso."
### [Fala]
Uma AUC de 0,95 numa tabela fácil e de 0,75 numa difícil não estão na mesma escala. Entre tabelas, compara-se a posição. Em cada dataset ordeno os modelos, e o rank médio é a posição média de cada um. O teste de Friedman pergunta se as diferenças entre ranks médios superam o acaso, com cada dataset como uma observação, nunca cada dobra. Se ele rejeita, sei que há diferença, mas não onde.
### [Se perguntarem]
- **(apoio)** Como se calcula o rank médio? **R:** Num exemplo inventado, quem fica em primeiro numa tabela e em terceiro noutra tem rank médio dois. Em cada dataset os modelos são ordenados do melhor ao pior, e a média é tirada sobre os datasets. *Âncora: cap. 2, seção 2.5.*
- **(A17)** Que suposições o Friedman faz? E por que reportar também a correção de Iman-Davenport? **R:** Ele supõe pouco: que os datasets são independentes entre si e que, dentro de cada um, dá para ordenar os modelos. Não supõe normalidade nem que a AUC de um dataset seja comparável à de outro. A independência é razoável, mas não perfeita, e a dissertação não discute dependência entre datasets. A estatística clássica é aproximada por um qui-quadrado, conservadora com poucos datasets; a correção de Iman-Davenport transforma a mesma estatística numa F, menos conservadora. No núcleo binário as duas rejeitam: qui-quadrado de 31,3 e F de 4,1. E rejeitar diz só que alguma diferença existe. *Âncora: cap. 2, seção 2.5; cap. 4, seção 4.1; contexto para as suposições: Demšar (2006).*
- **(A23)** "O dataset é a unidade de análise, nunca a dobra." Por quê? Com cinco dobras você teria cinquenta observações em vez de dez. **R:** Teria cinquenta números, mas não cinquenta observações independentes. As dobras de um mesmo dataset compartilham a maior parte dos exemplos de treino; são cinco fotos quase iguais do mesmo problema. Contá-las como repetições inflaria a evidência, e os p-valores ficariam pequenos por construção. Isso se chama pseudo-replicação. A pergunta do trabalho é sobre problemas tabulares em geral, e a amostra dessa população são os datasets. Além disso, neste protocolo as dobras externas são otimistas. O preço é poder baixo, e eu declaro. *Âncora: cap. 2, seção 2.5; cap. 3, seções 3.1 e 3.7.*
- **(A17)** Por que não uma ANOVA sobre as métricas? **R:** Porque as métricas não são comensuráveis entre datasets nem têm por que ser normais. O Friedman trabalha com postos dentro de cada dataset e dispensa as duas suposições. *Âncora: cap. 2, seção 2.5.*
### [Cuidado]
- Não diga "o Friedman mostrou que o modelo X é melhor". Diga "o Friedman diz só que alguma diferença existe; não diz onde".

## c3 · c3-cd · L1 · P
### [Tela]
"CD = 4,77 (k = 11, N = 10)". Legenda: o pós-teste de Nemenyi dá a diferença crítica: 4,77 posições com 11 modelos e 10 datasets; 6,27 com 14. Só distâncias maiores separam dois modelos.
### [Fala]
Para saber onde, o pós-teste de Nemenyi dá uma régua, a diferença crítica: dois modelos só se separam se os ranks médios distam mais que ela. Com onze modelos e dez datasets, ela vale 4,77 posições; com catorze, 6,27. A régua é larga porque protege todos os pares de uma vez. Ficar abaixo dela quer dizer não separados, não iguais. Para afirmar igualdade, preciso de outro instrumento.
### [Se perguntarem]
- **(A18)** De onde vem o q alfa da fórmula? Por que o teste é conservador? **R:** O q alfa vem da distribuição da amplitude studentizada, que descreve a maior distância esperada entre k médias quando não há diferença real. Por isso ele já corrige para todas as comparações de uma vez. É conservador por três razões: controla o erro sobre todos os pares, 55 com onze modelos e 91 com catorze, mesmo que só alguns interessem; usa só postos, não magnitudes; e a régua cresce com o número de modelos e encolhe devagar com o número de datasets. *Âncora: cap. 2, seção 2.5; cap. 4, seções 4.1 e 4.4.*
- **(A18)** Por que Nemenyi, e não Bergmann-Hommel ou comparações contra um controle? **R:** A dissertação não discute essas alternativas, e eu digo isso sem rodeio. O que ela registra é o uso conjunto: o Nemenyi é o padrão do diagrama de diferença crítica, e para pares específicos há Wilcoxon com correção de Holm, que usa magnitudes. Minha leitura, que é inferência: comparar contra um controle pede um modelo de referência definido de antemão, e aqui o líder muda entre as grades, TabPFN no núcleo e TabFM na de 14. E nenhuma conclusão de equivalência depende do pós-teste; ela vem do teste bayesiano. *Âncora: cap. 2, seção 2.5; cap. 3, seção 3.7; alternativas não discutidas na dissertação.*
- **(N16)** O rank de um modelo muda quando entram modelos novos na comparação? Isso não torna o Nemenyi arbitrário? **R:** Muda, e é por isso que eu reporto as duas grades separadas. O TabPFN tem rank médio 3,2 entre os onze do núcleo e 4,2 entre os catorze; ele não piorou, entrou um modelo à frente e a comparação mudou. A diferença crítica também cresce, de 4,77 para 6,27. Postos médios são sempre relativos ao conjunto comparado. Os testes pareados que eu uso, o Wilcoxon e o bayesiano, olham só as diferenças do par e não dependem de quem mais está na grade. *Âncora: cap. 4, seções 4.1 e 4.4.*
### [Cuidado]
- Não diga "sob a mesma barra, os modelos são iguais". Diga "não são estatisticamente distinguíveis por este teste, o que não quer dizer iguais".
- Não diga "escolhi o Nemenyi porque é o melhor pós-teste". Diga "é o padrão do diagrama; as alternativas não foram discutidas na dissertação".

## c3 · c3-cd · L2 · R
### [Fala]
Mesma tela; sigo.

## c3 · c3-piso · L1 · R
### [Tela]
"Com cinco datasets, é impossível rejeitar a 5%": menor p bilateral = 2/2^N; N = 5: piso de 0,0625. Texto novo: por isso os testes são lidos nos 10 binários, onde Friedman e Nemenyi têm algum poder.
### [Fala]
Para pares específicos eu uso o teste de Wilcoxon pareado, que olha as diferenças entre dois modelos, dataset a dataset. O p-valor é a chance de ver um resultado tão ou mais extremo se não houvesse diferença. Esse teste tem um piso aritmético: com N datasets, o menor p-valor bilateral possível é dois dividido por dois elevado a N. Com os cinco datasets de regressão, o piso é 0,0625, e rejeitar a 5% é impossível, por maior que seja o efeito. Por isso os testes são lidos nos dez binários, onde Friedman e Nemenyi têm algum poder. A conta do piso vem a seguir.
### [Se perguntarem]
- **(A19)** Então a regressão não tem diferença significativa entre os modelos? **R:** Não posso ler assim. O piso existe por aritmética, e não por ausência de efeito. O TabFM tem rank médio 1,2 nos cinco datasets de regressão, e o teste não pode nem confirmar nem negar essa liderança. Por isso as conclusões de regressão se apoiam em ranks e tamanhos de efeito, lidos de forma descritiva, e nenhuma conclusão central depende de significância numa tarefa sem poder. *Âncora: cap. 3, seções 3.7 e 3.9 (limitação 4); cap. 4, seções 4.1 e 4.4.*
- **(N17)** O Wilcoxon com correção de Holm foi anunciado no protocolo. O que ele deu nos binários? **R:** Não rejeitou nenhum par; isso está na dissertação. Na grade de 14 são 91 pares, e o menor p ajustado é 0,178. A conta de por que ele nem poderia rejeitar está na tela seguinte; a dissertação a escreve para os 91 pares. *Âncora: cap. 4, seção 4.4; `results/aggregated/wilcoxon_binary.csv`.*
### [Cuidado]
- Não diga "nos binários os testes têm poder". Diga "Friedman e Nemenyi têm algum poder; o par a par corrigido não rejeita nenhum par, e nem poderia".
- Não diga "na regressão não há diferença". Diga "o teste não pode rejeitar, por aritmética; a leitura é descritiva".

## c3 · c3-r-piso · L1 · R · NOVA
### [Tela]
"De onde vem o piso de 0,0625": 5 datasets, 5 diferenças, 2⁵ = 32 combinações de sinais, igualmente prováveis sob H0; o caso mais extremo, 5 a 0, vale 1 em 32; bilateral: 2/32 = 0,0625, acima de 0,05 antes de qualquer correção; nos binários, 91 pares com Holm: menor p possível, 91 × 2/2¹⁰ = 0,178.
### [Fala]
De onde vem o 0,0625? Com cinco datasets tenho cinco diferenças. Se não há diferença real, cada uma tem a mesma chance de ser positiva ou negativa: são 32 combinações de sinais, igualmente prováveis. O caso mais extremo, um modelo ganhar nos cinco, é uma em 32. No teste bilateral conta também o extremo oposto: duas em 32, 0,0625. O raciocínio se repete nos binários com a correção de Holm: o menor p teria de passar alfa sobre 91, o que equivale a 91 vezes dois sobre 1.024, 0,178. Nenhum par poderia rejeitar. A equivalência, portanto, vem do teste bayesiano.
### [Se perguntarem]
- **(A19)** Mostre a conta do piso passo a passo. **R:** Ordeno as cinco diferenças pelo tamanho e dou postos de um a cinco. A estatística soma os postos das diferenças positivas; vai de zero a quinze. Sem diferença real, cada posto recebe sinal de mais ou de menos com chance de metade: 32 atribuições, cada uma com probabilidade de um em 32. A soma quinze acontece em uma só, a soma zero em outra. O p bilateral do caso mais extremo é dois em 32, 0,0625. Num exemplo inventado, diferenças de 0,1 a 0,5 ou de 10 a 50, todas a favor do mesmo modelo, dão o mesmo p: o teste só vê postos e sinais. *Âncora: cap. 2, seção 2.5; cap. 3, seção 3.7; a derivação passo a passo é aritmética minha, não está escrita na dissertação.*
- **(N17)** Com 55 ou 91 pares e 10 datasets, o Wilcoxon com Holm tinha como rejeitar algum par? **R:** Não tinha, e é aritmética. Com dez datasets, o menor p bilateral é dois sobre 1.024, cerca de 0,002. A correção de Holm compara o menor p com alfa dividido pelo número de comparações, e para no primeiro que não passa; na forma de p ajustado, multiplica o menor por esse número. Com os 55 pares do núcleo, dá 0,107; com os 91 da grade de 14, dá 0,178, que é exatamente o menor valor no arquivo de resultados. Os dois ficam acima de 5%, e o Holm para já no primeiro. Então "nenhum par rejeitado" não é evidência de empate; a equivalência vem do teste bayesiano. A dissertação escreve a conta dos 91 pares; a dos 55 é aritmética minha. *Âncora: cap. 4, seção 4.4; `results/aggregated/wilcoxon_binary.csv` (mínimo 0,1777).*
- **(N17)** E sem a correção, algum par passaria? **R:** Sem correção, o par mais forte é TabFM contra XGBoost, com p de 0,037 e nove vitórias em dez datasets. Esse número não está na dissertação, e eu não o chamo de significativo: é um p não corrigido, olhado depois de ver quem lidera. A liderança do TabFM se apoia na consistência entre datasets e no tamanho de efeito, e eu digo isso assim. *Âncora: recálculo sobre `results/aggregated/test_results.csv`, fora da dissertação; cap. 4, seção 4.4 (em que a liderança se apoia).*
- **(A19)** A partir de quantos datasets o piso deixa de impedir a rejeição? **R:** Pela mesma fórmula, com seis datasets o piso é 0,03125, o primeiro abaixo de 5% para um único teste. Com três, é 0,25. Com dez, 0,002. Na destilação o problema não aparece, porque lá são vinte datasets. *Âncora: cap. 2, seção 2.5 (a fórmula); os valores para outros N são aritmética.*
### [Cuidado]
- Não diga "o Wilcoxon confirmou o empate nos binários". Diga "o par a par corrigido não poderia rejeitar nenhum par; a equivalência vem do teste bayesiano".
- Não cite "p = 0,037" como resultado significativo. Se citar, diga "sem correção, e fora da dissertação".

## c3 · c3-rope · L1 · P
### [Tela]
"O teste frequentista pode rejeitar a igualdade, mas não pode estabelecê-la." ROPE: ±0,01 de AUC, sobre a diferença típica de AUC entre dois modelos. Leniente: massa esperada na ROPE > 0,5. Estrito: a ROPE é a maior componente em 95% das amostras.
### [Fala]
O teste frequentista sabe rejeitar a igualdade, mas não afirmá-la. Para afirmar, uso um teste bayesiano com uma ROPE, a região de equivalência prática: diferenças que trato como irrelevantes, aqui um ponto percentual de AUC para cada lado. O teste estima a probabilidade de a diferença típica entre dois modelos cair dentro dessa faixa. Leio com um critério leniente e um estrito. O raio é convenção declarada, não pré-registrada.
### [Se perguntarem]
- **(apoio)** O que dizem exatamente os critérios leniente e estrito? **R:** No leniente, a equivalência é mais provável que as alternativas somadas: massa esperada na ROPE acima de 0,5. No estrito, a ROPE é a região mais provável em 95% das amostras. *Âncora: cap. 3, seção 3.7; cap. 2, seção 2.5.*
- **(A20)** O que é a posterior nesse teste bayesiano de postos com sinal? **R:** É a distribuição de três probabilidades depois de ver os dados: a de a diferença típica cair dentro da faixa, à esquerda dela ou à direita. Na prática, o método junta as dez diferenças de AUC observadas, sorteia pesos para elas muitas vezes, 30 mil aqui, e em cada sorteio calcula as três fatias. Cada sorteio é um mundo possível compatível com os dados. Os dois critérios são dois resumos dessa mesma nuvem, e não dão o mesmo número. O método é de Benavoli e colegas, de 2017, e está citado na dissertação. *Âncora: cap. 2, seção 2.5; cap. 3, seção 3.7; contexto: Benavoli et al. (2017).*
- **(A21)** Por que ±0,01 de AUC? **R:** É uma convenção declarada, não uma constante da área: diferenças menores que um ponto percentual de AUC são tratadas como irrelevantes na prática. Não há derivação desse valor a partir de custo ou de ruído de medição. Minha leitura, que é inferência, é que a faixa é da ordem do ruído do hold-out nos datasets grandes, onde a meia-largura do intervalo é 0,005, e bem menor que ele nos pequenos. A faixa é só de AUC; não há ROPE definida para log-loss ou RMSE. *Âncora: cap. 3, seções 3.7 e 3.9 (limitações 3 e 14); cap. 2, seção 2.5.*
- **(A21)** E se o raio fosse outro? **R:** Eu mostro os três. Com 0,005, dois de dez modelos são equivalentes ao líder no critério leniente e nenhum no estrito. Com 0,01, oito e três. Com 0,02, dez e cinco. O empate vale de um ponto percentual para cima e enfraquece abaixo, e é mais forte para os GBDTs que para as redes. Isso volta na cena seguinte. *Âncora: cap. 4, seção 4.1; `results/aggregated/rope_sensitivity.csv`.*
### [Cuidado]
- Não diga "a ROPE foi definida a priori". Diga "é uma convenção declarada, fixada depois do início da análise, com sensibilidade em três raios".
- Não diga "provei que os modelos são iguais". Diga "com estes dez datasets, esta faixa e este prior, a equivalência prática é a região mais provável".

## c3 · c3-roperes · L1 · R
### [Tela]
"Duas ressalvas da própria análise": o prior põe uma pseudo-observação dentro da ROPE (peso 0,6); raio e cortes fixados depois do início da análise.
### [Fala]
A própria análise bayesiana tem duas ressalvas, e eu as digo junto. A primeira: o método precisa de um ponto de partida, o prior. Aqui ele é uma pseudo-observação, uma observação fictícia de diferença zero, com peso 0,6 contra dez observações reais de peso um. Como zero está dentro da ROPE, ela puxa um pouco para a equivalência, e puxa mais quando há poucos dados. A segunda: o raio e os cortes de decisão foram fixados depois que a análise começou. A resposta é repetir a análise com raios de 0,005, 0,01 e 0,02, o que eu mostro na cena seguinte.
### [Se perguntarem]
- **(A20)** O que é a pseudo-observação de peso 0,6, e por que ela puxa para a equivalência? **R:** É o prior do método: uma observação fictícia colocada na diferença zero. Como zero está dentro da faixa de equivalência, ela soma um pouco de massa a essa região. Pela minha conta, que não está escrita na dissertação, o peso esperado dela é 0,6 sobre 10,6, perto de 6% com dez datasets; com cinco seria perto de 11%. O texto declara o efeito: com poucos datasets, ela puxa o resultado para a equivalência. O peso 0,6 é escolha minha declarada; o padrão da biblioteca de referência é 0,5. *Âncora: cap. 2, seção 2.5; `src/evaluation/enrichments.py`; os percentuais são aritmética.*
- **(A20)** O resultado muda se o peso do prior mudar? **R:** A dissertação não reporta essa sensibilidade; reporta a do raio. Há um comentário no código dizendo que a contagem de equivalências é estável para pesos de 0,5, 0,6 e 1,0, mas eu não apresento isso como resultado, porque não está no texto nem foi refeito. É um limite. *Âncora: cap. 2, seção 2.5; sensibilidade ao peso não discutida na dissertação.*
- **(A21)** O raio foi fixado depois de a análise começar. Isso não é uma ameaça? **R:** É uma ameaça real, e está declarada entre as limitações: eu poderia ter escolhido o raio que produz o empate. A resposta é mostrar a análise em três raios, metade, o primário e o dobro, e mostrar onde a conclusão quebra: ela vale de 0,01 para cima e enfraquece em 0,005. Isso não transforma a análise em pré-registrada. As hipóteses pré-registradas do trabalho são as da destilação e as da complementaridade; esta leitura bayesiana não é, e eu separo as duas coisas. *Âncora: cap. 3, seções 3.1 e 3.9 (limitação 14); cap. 4, seção 4.1.*
### [Cuidado]
- Não diga "o prior é neutro". Diga "o prior fica dentro da ROPE e puxa para a equivalência; isso está declarado".
- Não diga "a sensibilidade resolve a falta de pré-registro". Diga "ela mostra onde a conclusão vale e onde enfraquece".

## c3 · c3-efeito · L1 · R
### [Tela]
"Significância não mede relevância": d de Cohen pareado, d_z = d̄ / s_d; razão de correlação η² sobre os ranks, que reparte a variância em família, modelo e resíduo.
### [Fala]
Significância não mede relevância: um p-valor diz se a diferença se distingue do acaso, não se ela é grande. Para o tamanho eu uso o d de Cohen pareado: a diferença média entre dois modelos dividida pelo desvio-padrão dessas diferenças entre datasets. Para repartir a variação das posições eu uso o η², eta ao quadrado: quanto se explica pela família, quanto pelo modelo dentro da família, e o que sobra, o resíduo. O resíduo junta a interação entre modelo e dataset com o ruído de medição, porque há uma medição por célula. Os valores aparecem na cena do empate.
### [Se perguntarem]
- **(A22)** Dê um exemplo do d de Cohen pareado. **R:** TabPFN contra XGBoost, nos dez binários: a vantagem média do TabPFN é de 0,002 de AUC, e o desvio-padrão das diferenças é de 0,008. A razão dá 0,28. Quer dizer que a vantagem média é cerca de um quarto da sua própria oscilação entre datasets. A dissertação lê os efeitos como pequenos a médios dentro do grupo da frente e grandes só contra o fundo da grade: TabNet contra TabPFN dá menos 1,54. Um cuidado: o d é relativo à variabilidade das diferenças, não à escala da métrica, e a dissertação não dá intervalo para ele. *Âncora: cap. 4, seção 4.1; `results/aggregated/cohens_d_binary.csv`; média e desvio são recálculo.*
- **(A22)** O que o η² deu, e por que o resíduo junta interação e ruído? **R:** No núcleo binário, o modelo explica 0,31 da variação dos postos: 0,20 entre famílias e 0,11 entre modelos da mesma família. O resíduo é 0,69. Ele junta duas coisas que eu não consigo separar: um modelo ir melhor num dataset que noutro, que é a interação, e o ruído de medição. Para separar seriam precisas várias medições por célula, e eu tenho uma, a do cofre. Não aparece efeito de dataset porque os postos são atribuídos dentro de cada dataset. *Âncora: cap. 4, seção 4.1; cap. 2, seção 2.5.*
### [Cuidado]
- Não diga "80% da variância é dentro da família". Diga "0,20 família, 0,11 modelo dentro da família, 0,69 resíduo".
- Não diga "o efeito é pequeno segundo as faixas de Cohen". Diga "a dissertação lê como pequeno a médio dentro do grupo da frente".

## c3 · c3-r-testes · L1 · R · NOVA
### [Tela]
"Cada teste responde a uma pergunta": Friedman (os ranks diferem mais que o acaso?) · Nemenyi (quais pares se separam? CD 4,77 no núcleo, 6,27 na grade de 14) · Wilcoxon (para um par, as diferenças tendem a um lado? com N = 10, p mínimo ≈ 0,002) · Holm (muitos testes, régua mais exigente; com 91 pares, p mínimo 0,178) · sinal (só conta vitórias; destilação, 16 de 20) · bayesiano com ROPE (afirma equivalência).
### [Fala]
Um mapa dos testes, cada um com a sua pergunta. O Friedman acusa que existe diferença em algum lugar. O Nemenyi procura quais pares se separam, e exige uma distância mínima, a diferença crítica. O Wilcoxon olha um par de cada vez, usando o lado de cada diferença e também a ordem das magnitudes. O Holm deixa a régua mais exigente quando se testa muito. O teste de sinal só conta o lado de cada diferença, as vitórias: é o da destilação. E só o bayesiano afirma equivalência.
### [Se perguntarem]
- **(F11)** O Friedman rejeitou: isso não diz quem é melhor? **R:** Não. Rejeitar diz só que alguma diferença existe entre os ranks médios. No núcleo, qui-quadrado de 31,3; quem se separa de quem é pergunta do pós-teste. *Âncora: cap. 2, seção 2.5; cap. 4, seção 4.1.*
- **(F12)** Por que a diferença crítica é tão grande? **R:** Porque cresce com o número de modelos e cai devagar com o número de datasets: 4,77 com 11 modelos e 6,27 com 14, sempre em 10 datasets binários. Estar sob a mesma barra quer dizer não distinguível, não igual. *Âncora: cap. 2, seção 2.5; cap. 4, seções 4.1 e 4.4.*
- **(F13)** Por que o Wilcoxon e não só o Nemenyi? **R:** Porque usa, além do lado de cada diferença, a ordem das magnitudes, então tem mais poder para um par específico. O teste de sinal conta só o lado. O limite é aritmético: com N datasets, o menor p bilateral é 2 dividido por 2 elevado a N; com 10, cerca de 0,002. *Âncora: cap. 2, seção 2.5.*
- **(F14)** O que o Holm faz, e por que nenhum par passou? **R:** Ordena os p, compara o menor com alfa sobre o número de testes, o seguinte com alfa sobre um a menos, e assim por diante; no primeiro que não passa, para, e dali em diante nada é rejeitado. Controla a chance de ao menos um falso positivo. Com 91 pares, o menor p bilateral, cerca de 0,002, teria de ficar abaixo de 0,05 sobre 91; na forma equivalente, 91 vezes 2 sobre 1.024 dá cerca de 0,178: nenhum par poderia passar. A dissertação escreve essa conta; o arquivo de resultados tem mínimo 0,1777. *Âncora: cap. 2, seção 2.5; cap. 3, seção 3.7; `results/aggregated/wilcoxon_binary.csv`.*
### [Cuidado]
- Não diga "os testes mostraram que os modelos são iguais". Diga "o pós-teste não separa; a equivalência vem do bayesiano, com faixa declarada".

## c3 · c3-lim · L1 · P
### [Tela]
"Sob a mesma barra não quer dizer iguais. Com poucos datasets, o teste enxerga pouco." O que fica desta cena: cofre, orçamento declarado, ranks, e os limites de poder ditos antes dos resultados.
### [Fala]
Antes de qualquer resultado, o limite. Com dez, três e cinco datasets, os testes enxergam pouco: isso é poder baixo. Na multiclasse a leitura é descritiva, e na regressão o piso do p-valor impede qualquer rejeição. Por isso, sob a mesma barra não quer dizer iguais. Foi uma escolha: profundidade de protocolo em cada célula, em vez de muitos datasets. Agora, o primeiro resultado: o empate.
### [Se perguntarem]
- **(A23)** Se o poder é baixo, por que não usar as dobras como observações e ganhar N? **R:** Porque seria pseudo-replicação: contar como independentes medições que compartilham os mesmos dados. Pela minha conta, dois treinos de uma validação de cinco dobras compartilham três quartos dos exemplos. E a variação entre dobras responde se o modelo é estável naquele dataset; a pergunta do trabalho é se ele é melhor em geral, e isso só a variação entre datasets responde. A mitigação declarada é outra: não afirmar vencedor único, sustentar equivalências pela análise bayesiana e nomear o limite onde ele pesa. *Âncora: cap. 3, seções 3.1, 3.7 e 3.9 (limitação 4); os três quartos são aritmética.*
- **(N17)** Então, nos binários, o que de fato tem poder para decidir alguma coisa? **R:** O Friedman e o Nemenyi têm algum poder com dez datasets: o Friedman rejeita a igualdade global, e o Nemenyi separa o topo do fundo da grade. O par a par de Wilcoxon com correção de Holm não poderia rejeitar nenhum par, por aritmética: o menor p ajustado possível é 0,107 com 55 pares e 0,178 com 91. A leitura de equivalência no topo vem do teste bayesiano, com as ressalvas dele. *Âncora: cap. 4, seções 4.1 e 4.4; `results/aggregated/wilcoxon_binary.csv`; a impossibilidade após Holm com 91 pares está no cap. 4, seção 4.4; a de 55 pares é aritmética.*
- **(A18)** "Sob a mesma barra não quer dizer iguais": então o que quer dizer? **R:** Quer dizer que este teste, com este número de datasets, não tem resolução para separar os modelos. Falta de poder para separar não é evidência de equivalência. É por isso que existe a camada bayesiana: ela é o instrumento que pode afirmar equivalência prática, dentro de uma faixa declarada. *Âncora: cap. 2, seção 2.5; cap. 4, seção 4.1.*
### [Cuidado]
- Não diga "os testes mostram que os modelos empatam". Diga "os testes de posto não separam o topo; a equivalência prática é afirmada pelo teste bayesiano, dentro de ±0,01 de AUC".
- Não diga "dezoito datasets são suficientes". Diga "escolhi profundidade de protocolo em vez de largura de N, e o poder baixo está declarado".

---

# Cena 4: O empate

> Tempo do caminho principal: 3,8 min · 8 paradas principais · 8 de reserva
> Ideia da cena em uma frase: no núcleo de 11 modelos, o topo da classificação binária é um empate com critério declarado (os três GBDTs equivalem ao TabPFN dentro de um ponto de AUC), e esse empate é um agregado com exceções mapeadas.
> De onde venho e para onde vou: venho da cena 3, que montou a régua (hold-out, ranks, Friedman, Nemenyi e ROPE), e vou para a cena 5, que explica como o líder desse empate, um modelo que não treina na tabela, consegue prever.

## c4 · c4-cap · L1 · P
### [Tela]
Cartela da cena: "CENA 4 · O empate · O topo da classificação binária tem um vencedor?".
### [Fala]
Montada a régua, agora meço: no topo da classificação binária, a tarefa de responder sim ou não, existe um vencedor? Uso o núcleo de onze modelos: três GBDTs, comitês de árvores treinadas em sequência, sete redes neurais e o TabPFN, um foundation model, modelo pré-treinado que prevê numa tabela nova sem ser treinado nela.

## c4 · c4-fig · L1 · P
### [Tela]
A figura real da dissertação, o diagrama de diferença crítica do núcleo de 11 nos 10 datasets binários. A barra do topo liga o TabPFN (3,20) ao MLP (7,90). Friedman χ² = 31,3 · CD = 4,77.
### [Fala]
Cada modelo ocupa o seu rank médio nos dez datasets, pela AUC, que mede se o modelo ordena bem os casos. O teste de Friedman rejeita a igualdade dos onze. Mas o pós-teste de Nemenyi exige 4,77 posições, a diferença crítica, para separar dois modelos, e do TabPFN ao MLP são 4,70. O topo fica sob a mesma barra. Não separado ainda não é igual.
### [Se perguntarem]
- **(A24)** O Friedman rejeita a igualdade, mas o Nemenyi não separa o topo. Isso não é uma contradição? **R:** Não é, porque são duas perguntas diferentes. O Friedman olha os onze modelos de uma vez e pergunta se todos têm o mesmo rank médio; a resposta é não, com qui-quadrado de 31,3. O Nemenyi pergunta, par a par, se dois modelos específicos estão separados, e para proteger 55 comparações simultâneas exige 4,77 posições de distância. A diferença que o Friedman enxergou está entre o topo e o fundo: refazendo a conta sobre os ranks, TabPFN, XGBoost e CatBoost ficam separados do TabNet, por 6,4, 5,6 e 5,3 posições, e nenhum outro par passa de 4,77. Existe diferença na grade, mas ela não está no topo. *Âncora: cap. 4, seção 4.1; cap. 2, seção 2.5; os três pares separados são conta sobre o artefato `results/aggregated/test_results.csv`, não estão escritos na dissertação.*
- **(A25)** Como se lê esse diagrama? A barra do TabPFN ao MLP quer dizer que os dois são iguais? **R:** O diagrama é uma régua de posições: cada modelo fica no ponto do seu rank médio, e uma barra une os modelos cuja distância é menor que a diferença crítica, 4,77. Do TabPFN ao MLP são 4,70, então os dois ficam sob a mesma barra por sete centésimos. Isso quer dizer que este teste, com dez datasets, não tem resolução para separá-los, e não que são iguais. A análise bayesiana mostra o quão frágil é esse caso: a massa de equivalência do MLP é 0,508, praticamente meio a meio. *Âncora: cap. 2, seção 2.5; cap. 4, seção 4.1.*
- **(A25)** Por que a barra é tão larga? **R:** Porque a diferença crítica cresce com o número de modelos e encolhe devagar com o número de datasets, com a raiz de N. Numa ilustração com dados inventados: se os mesmos ranks médios viessem de 20 datasets, a diferença crítica seria 3,38 e o MLP ficaria separado do TabPFN. O teste não teria mudado de opinião sobre o MLP; só teria ganhado resolução. A dissertação diz isso com todas as letras: não separável pode querer dizer só falta de poder para separar. *Âncora: cap. 2, seção 2.5; cap. 4, seção 4.1; a conta com N = 20 é ilustração.*
### [Cuidado]
- Não diga "o Friedman rejeita, mas o Nemenyi não separa", como se houvesse tensão. Diga "o Friedman diz que há diferença em algum lugar; o Nemenyi mostra que ela está entre o topo e o TabNet".
- Não diga "o MLP empata com o TabPFN". Diga "o pós-teste não separa o TabPFN do MLP".
- Não diga que as árvores vão bem porque as redes "overfitam". A cena mede posições; não testa causa.

## c4 · c4-rope · L1 · P
### [Tela]
"Equivalência prática: 8 de 10 pelo critério leniente". ROPE de ±0,01 de AUC, cada não líder contra o TabPFN.
### [Fala]
Um teste que não rejeita não prova igualdade. Então declaro antes o que é diferença irrelevante: um ponto de AUC para cada lado, a ROPE, região de equivalência prática. Num exemplo inventado, 0,912 contra 0,915 cai dentro. O teste bayesiano estima a probabilidade de a diferença típica cair ali. No critério leniente, que pede equivalência mais provável que o resto, oito dos dez equivalem ao TabPFN. O estrito diz outra coisa.
### [Se perguntarem]
- **(A26)** O que exatamente o teste bayesiano devolve, e o que é o critério leniente? **R:** O teste bayesiano de postos com sinal devolve três probabilidades que somam um: a diferença típica cair à esquerda da faixa, dentro dela ou à direita. O critério leniente pede só que a massa esperada dentro da faixa passe de 0,5, isto é, que a equivalência seja mais provável do que as duas alternativas somadas. É essa afirmação, bem mais fraca, que chega a oito de dez. *Âncora: cap. 2, seção 2.5; cap. 4, seção 4.1.*
- **(A26)** Quem são os dois que ficam fora até do leniente? **R:** O STab e o TabNet. Refazendo a conta com a função do repositório, a massa de equivalência é 0,450 para o STab e 0,181 para o TabNet, que tem 0,983 de probabilidade de inferioridade. A dissertação curta publica só quatro valores por modelo, os três GBDTs e o MLP; os demais são recálculo sobre o artefato, por amostragem, e podem variar na terceira casa. *Âncora: cap. 4, seção 4.1; os valores de STab e TabNet vêm de `src/evaluation/enrichments.py` sobre `results/aggregated/test_results.csv`, não do texto.*
- **(apoio)** O que o critério leniente exige, em uma frase? **R:** Que a equivalência seja mais provável que as duas alternativas somadas. É um critério fraco, e por isso a afirmação que sustento é a do estrito. *Âncora: cap. 2, seção 2.5; cap. 4, seção 4.1.*
### [Cuidado]
- Não diga "oito de dez empatam com o líder" sem a palavra "leniente". Diga "oito de dez pelo critério leniente, três de dez pelo estrito, com faixa de um ponto de AUC".

## c4 · c4-estrito · L1 · P
### [Tela]
"Pelo critério estrito, só 3 de 10: os três GBDTs." XGBoost 0,999 · LightGBM 0,992 · CatBoost 0,957 · e o MLP mal passa do limiar leniente: 0,508.
### [Fala]
O critério estrito exige que a equivalência seja a hipótese mais provável em 95% das amostras da posterior, a crença do teste depois dos dados. Só passam os três GBDTs. É a afirmação que sustento: dentro de um ponto de AUC, os GBDTs equivalem ao TabPFN. Com raio de meio ponto, ela enfraquece. E esse empate é uma média, que esconde exceções.
### [Se perguntarem]
- **(A26)** Há dois critérios. Qual afirmação o senhor faz, afinal, em voz alta? **R:** A que eu sustento é a estrita: no núcleo de onze modelos, com uma faixa de equivalência de mais ou menos um ponto de AUC, os três GBDTs são praticamente equivalentes ao TabPFN. Ali a equivalência é a hipótese mais provável em mais de 95% das amostras da posterior. A contagem de oito em dez vem do critério leniente, que diz só que a equivalência é mais provável do que as duas alternativas somadas. Eu sempre cito as duas juntas e com o raio: três de dez no estrito, oito de dez no leniente, e a conclusão enfraquece se o raio cair para meio ponto. *Âncora: cap. 4, seção 4.1; cap. 2, seção 2.5.*
- **(N23)** O líder contra o qual o empate é medido é o TabPFN com o checkpoint que viu dados reais. O empate foi refeito com o checkpoint só sintético? **R:** Não foi refeito, e isso é um limite; a dissertação não discute esse ponto. O que eu tenho é a medida da diferença: trocar o checkpoint muda a AUC do TabPFN em dois décimos de milésimo na mediana, e em cinco milésimos nos dois piores casos. Como a faixa de equivalência é de dez milésimos, a minha leitura é que a troca não deve mover os três GBDTs; para quem passa por pouco no leniente, como o MLP, eu não sei dizer sem refazer a conta. *Âncora: cap. 3, seção 3.9 (sensibilidade do checkpoint); a direção esperada é inferência minha.*
- **(apoio)** Quais são os três valores do critério estrito, e o do MLP? **R:** XGBoost 0,999, LightGBM 0,992 e CatBoost 0,957, todos acima de 0,95. O MLP tem massa de equivalência de 0,508: passa no leniente, meio a meio, e não no estrito. *Âncora: cap. 4, seção 4.1.*
### [Cuidado]
- Não diga "provamos que são iguais". Diga "praticamente equivalentes em AUC dentro de um ponto, pelo critério estrito".
- Não diga "os GBDTs empatam com os foundation models". O empate é do núcleo de 11, contra o TabPFN; o TabFM só entra na cena 6.

## c4 · c4-raio · L1 · R
### [Tela]
"A conclusão depende do raio, e isso é dito." Tabela: raio da ROPE 0,005 · 0,01 · 0,02; leniente 2 · 8 · 10; estrito 0 · 3 · 5. O empate vale para raio ≥ 0,01 e enfraquece no mais apertado. Efeitos: TabPFN−XGBoost d = 0,28 · TabNet−TabPFN d = −1,54.
### [Fala]
A faixa de um ponto de AUC é uma convenção declarada, então eu mostro o que acontece se ela mudar. Com meio ponto, só dois passam no leniente e nenhum no estrito. Com dois pontos, dez e cinco. O empate vale para raio a partir de um ponto. Duas ressalvas vão junto: o prior do teste, a crença antes dos dados, põe uma pseudo-observação dentro da faixa, e o raio e os cortes foram fixados depois de a análise começar. O d de Cohen pareado, a diferença média dividida pelo desvio das diferenças, é 0,28 entre TabPFN e XGBoost. Sigo para a origem da variação.
### [Se perguntarem]
- **(A26)** Se o raio foi fixado depois de a análise começar, a conclusão não foi escolhida a dedo? **R:** O risco existe e está declarado como limitação: o raio e os cortes não foram pré-registrados. O que eu ofereço em troca é a sensibilidade inteira na tela: 2, 8 e 10 no leniente e 0, 3 e 5 no estrito, para raios de meio, um e dois pontos de AUC. Quem achar um ponto largo demais lê a coluna de meio ponto e vê que ali o empate estrito desaparece. *Âncora: cap. 4, seção 4.1; cap. 3, seções 3.7 e 3.9.*
- **(A26)** O prior não empurra o resultado para a equivalência? **R:** Empurra um pouco, e a dissertação diz isso. O prior coloca uma pseudo-observação de peso 0,6 dentro da faixa, e com dez datasets isso puxa na direção da equivalência. Por isso a afirmação forte fica restrita aos três GBDTs, que passam com folga no estrito. Eu não refiz a análise com outros pesos de prior. *Âncora: cap. 2, seção 2.5; cap. 4, seção 4.1.*

## c4 · c4-var · L1 · R
### [Tela]
"A identidade do modelo explica menos de um terço." Barra em três partes: família 0,20 · modelo 0,11 · resíduo 0,69.
### [Fala]
Uma pergunta natural é: qual família vence? Eu meço quanto essa pergunta explica. Pego os 110 ranks do núcleo, onze modelos em dez datasets, e reparto a variação com o η², a fração da variação explicada por cada fator. Saber a família explica 0,20. Saber o modelo dentro da família, mais 0,11. Os outros 0,69 são resíduo: o mesmo modelo mudando de posição de um dataset para outro, somado ao ruído de medição, que eu não separo com um valor por célula. A pergunta útil passa a ser qual modelo, neste dataset. É o que as próximas telas abrem.
### [Se perguntarem]
- **(A27)** O que esses três números mudam na pergunta "qual família vence"? **R:** O η² reparte a variação das posições. Saber a família explica 20%; saber qual modelo dentro da família, mais 11%; os outros 69% são o mesmo modelo mudando de posição de um dataset para outro. Então a pergunta "qual família?" responde a uma parte pequena do problema, e a pergunta útil é "qual modelo, neste dataset, sob quais restrições?". Isso não quer dizer que família não importa: dentro da parte explicada, ela responde por 64,5%. O ponto é que as duas fatias são pequenas diante do resíduo. *Âncora: cap. 4, seção 4.1; cap. 2, seção 2.5.*
- **(A27)** As famílias são desbalanceadas, 3 GBDTs, 7 redes e 1 foundation model. Isso não distorce a conta? **R:** Limita mecanicamente a fatia da família, e a dissertação declara isso, sem demonstrar o mecanismo. A minha leitura do porquê: 70 das 110 observações são de redes, então a média geral fica perto da média das redes e a maior família contribui pouco para a soma entre grupos. A conclusão não depende do valor exato de 0,20, e sim de o resíduo dominar. *Âncora: cap. 4, seção 4.1; cap. 3, seção 3.7; a explicação do mecanismo é inferência minha.*
- **(A27)** O resíduo de 0,69 é a interação entre modelo e dataset? **R:** É interação mais ruído, e eu não consigo separar os dois. Cada célula tem um único valor, de um hold-out e uma semente. Um modelo com réplicas por semente separaria as duas coisas; o meu desenho não permite, e a dissertação não discute essa alternativa. Também não há fatia do dataset, porque os ranks têm a mesma média em todo dataset. *Âncora: cap. 2, seção 2.5; cap. 4, seção 4.1.*
- **(N18)** A família "foundation model" tem um único modelo no núcleo. O efeito do TabPFN não está sendo contado como efeito de família? **R:** Está, e é um limite da conta. No núcleo, a família dos foundation models é o TabPFN sozinho, então tudo o que é próprio dele entra na fatia de família. Pela minha conta sobre a definição, cerca de um terço da fatia de família vem dele. Isso não muda a conclusão que eu tiro, que é sobre o resíduo, e eu não uso o 0,20 para dizer que família importa mais que modelo. *Âncora: cap. 4, seção 4.1; a conta é inferência minha sobre `src/evaluation/enrichments.py`, não está na dissertação.*
### [Cuidado]
- Não diga "0,69 é a interação modelo × dataset". Diga "0,69 é resíduo: interação mais ruído, inseparáveis com um valor por célula".
- Não diga "família não importa". Diga "família e modelo são pequenos diante do resíduo".
- Diga sempre "no núcleo de 11". Os valores não se transportam para a grade de 14.

## c4 · c4-rev · L1 · P
### [Tela]
"O empate é um agregado: as reversões condicionais." Desbalanceamento (leve · moderado · severo): GBDT 6,6 → 5,5 → 4,6 · redes 8,7 → 8,9 → 9,6 · FMs 3,3 · 4,1 · 2,7, à frente sem tendência. Multiclasse: STab e TabM (3,67) tomam o topo entre os não-FM; o melhor GBDT, XGBoost, em 6,0. Aviso: números da grade completa de 14; 3, 4 e 3 datasets por faixa: direção descritiva, não teste.
### [Fala]
Separei os binários em três faixas de desbalanceamento, a razão entre classe majoritária e minoritária. Do leve ao severo, o rank médio dos GBDTs melhora de 6,6 para 4,6, e o das redes piora. Na multiclasse, STab e TabM tomam o topo entre os que não são foundation models. Ranks da grade de 14, com três ou quatro datasets por faixa: direção, não teste. Agora, as KANs.
### [Se perguntarem]
- **(A28)** Como foram definidas as faixas de desbalanceamento? **R:** A medida é a razão entre a classe majoritária e a minoritária. Leve é abaixo de dois para um; moderada, de dois a cinco para um; severa, de cinco para um em diante. Ficam três, quatro e três datasets. Os cortes em dois e cinco são convenção minha: a dissertação não os justifica nem testa cortes alternativos, e eu trato isso como limitação. *Âncora: cap. 4, seção 4.3; a lista de datasets por faixa é recálculo sobre `results/aggregated/secondary_metrics_holdout.csv`.*
- **(A28)** Por que 3, 4 e 3 datasets por faixa não permitem um teste? **R:** Com três datasets numa faixa, o menor p bilateral de um teste de postos pareado é 0,25; com quatro, 0,125. Nenhum teste tem como rejeitar nada ali. Além disso, eu estaria comparando faixas definidas depois de ver os dados, e os mesmos datasets diferem em tamanho e em tipo de atributo, que se confundem com o desbalanceamento. Por isso leio só a direção: a posição relativa dos GBDTs melhora e a das redes piora. *Âncora: cap. 4, seção 4.3; cap. 2, seção 2.5 (a aritmética do piso).*
- **(A28)** Quais datasets caem na faixa severa? **R:** bank_marketing, give_me_some_credit e amazon_employee, com razões de cerca de 7,6, 14 e 16 para um. O amazon_employee é ao mesmo tempo o mais desbalanceado e o de variáveis categóricas de alta cardinalidade, onde o CatBoost lidera. É um exemplo de por que eu não atribuo causa ao desbalanceamento. *Âncora: cap. 4, seção 4.3; lista recalculada do artefato, não escrita na dissertação.*
- **(apoio)** Quanto as redes pioram com o desbalanceamento? **R:** O rank médio das redes vai de 8,7 no leve para 8,9 no moderado e 9,6 no severo. Os foundation models ficam à frente sem tendência: 3,3, 4,1 e 2,7. São ranks da grade de 14, direção descritiva. *Âncora: cap. 4, seção 4.3.*
### [Cuidado]
- Não diga "GBDT é melhor sob desbalanceamento". Diga "na direção descritiva, a posição relativa dos GBDTs melhora com o desbalanceamento".
- Avise que os ranks desta tela são da grade de 14, e não do núcleo de 11 das telas anteriores.

## c4 · c4-curvas · L1 · R
### [Tela]
"O cruzamento entre árvores e redes existe, mas muda de dataset para dataset": redes ultrapassam em 3 de 5 varridos · em adult o GBDT assume em n ≈ 4.000 · não há um "n crítico" universal. A legenda acrescenta: 2 de 4 sem year_prediction, onde a margem é de cerca de 0,8% no pool cheio.
### [Fala]
Outra condição é o tamanho. Para isolar esse efeito eu retreino seis modelos em fatias crescentes do conjunto de desenvolvimento, de 500 linhas até o total (o TabPFN para em 32.000 em três datasets), medindo sempre no mesmo hold-out, os 20% guardados desde o início. As redes passam as árvores e não devolvem a liderança em três de cinco datasets, cada um num ponto diferente. Em adult ocorre o inverso: o GBDT assume perto de quatro mil linhas. Então não existe um n crítico universal, isto é, um tamanho a partir do qual uma família passa a outra. E o TabPFN, nessa varredura?
### [Se perguntarem]
- **(A29)** Como a subamostragem foi feita? **R:** Eu retreino cada modelo em fatias crescentes do conjunto de desenvolvimento, de 500 linhas até o total, sempre medindo no mesmo hold-out do benchmark. O TabPFN para em 32.000 em higgs, jannis e year_prediction, porque a fatia seguinte passaria do contexto de 50.000. Cada fatia é sorteada três vezes, com estratificação, e os hiperparâmetros ficam fixos nos valores do dataset inteiro, para isolar o efeito do tamanho. Esse último ponto é limitação declarada: hiperparâmetros fixos podem desfavorecer modelos cuja melhor configuração muda muito com o tamanho. *Âncora: cap. 3, seções 3.8 e 3.9; cap. 4, seção 4.3.*
- **(A29)** Por que só 6 modelos e 5 datasets? **R:** São seis modelos representativos, dois GBDTs, três redes e o TabPFN, em cinco datasets grandes o bastante para varrer e que cobrem as três tarefas. A dissertação reconhece que a varredura qualifica o eixo de tamanho, mas não o reordena. Ela não dá uma justificativa explícita de custo para o recorte; eu respondo que é uma amostra de contraste, com 6 de 14 modelos e 5 de 18 datasets, e que isso limita o alcance da leitura. *Âncora: cap. 3, seção 3.8; cap. 4, seção 4.3.*
- **(A29)** O que quer dizer "não há um n crítico universal"? **R:** O n crítico seria o tamanho de treino a partir do qual uma família passa a outra. Nos dados, as redes ultrapassam os GBDTs em higgs, jannis e year_prediction, cada um num ponto diferente; em adult é o contrário, o GBDT assume perto de quatro mil linhas; e em give_me_some_credit o GBDT lidera do começo ao fim. Sem o year_prediction, onde a margem é de cerca de 0,8% de RMSE no pool cheio, são dois de quatro. Então não existe um tamanho mágico que eu possa recomendar. *Âncora: cap. 4, seção 4.3.*
### [Cuidado]
- Não diga "acima de tantas linhas as redes vencem". Diga "o ponto de cruzamento, quando existe, muda de dataset para dataset".

## c4 · c4-pfnpeq · L1 · R
### [Tela]
"Com poucos dados, o TabPFN lidera: 1,0 contra 2,8." Rank médio para n ≤ 4.000, TabPFN contra XGBoost, com subamostragem dentro de cada dataset, o que não confina a vantagem a datasets pequenos. A varredura cobre 6 dos 14 modelos, 5 dos 18 datasets e 3 sementes, sem o TabFM.
### [Fala]
No regime de poucos dados, até quatro mil linhas, o TabPFN tem a melhor métrica média nos cinco datasets varridos: rank 1,0, contra 2,8 do XGBoost. O limite vem junto. É subamostragem dentro de cada dataset, o que não confina a vantagem a datasets pequenos. A varredura cobre seis dos quatorze modelos, cinco dos dezoito datasets e três sementes, sem o TabFM. E os hiperparâmetros ficam fixos nos valores do dataset inteiro, o que pode desfavorecer os outros modelos nas fatias pequenas. A próxima tela mostra uma exceção de outro tipo, que o rank não mostra.
### [Se perguntarem]
- **(N19)** Como esse rank 1,0 é calculado? O TabPFN é o melhor em todo tamanho pequeno, em todo dataset? **R:** Não em todo ponto. Para cada dataset, eu tiro a média da métrica nos tamanhos de 500 a 4.000 linhas, ordeno os seis modelos por essa média e faço a média das posições nos cinco datasets. O TabPFN fica em primeiro nos cinco, por isso 1,0. Ponto a ponto há exceção: em adult, com quatro mil linhas, o CatBoost e o XGBoost já passam o TabPFN por um ou dois milésimos de AUC. A frase correta é: na média do regime de poucos dados, ele é o melhor dos seis modelos varridos. *Âncora: cap. 4, seção 4.3; o método e a exceção são leitura do artefato `results/learning_curve/curve.csv`.*
- **(A29)** Por que o TabFM não está na varredura? **R:** A dissertação não explica a ausência. A minha leitura, pelas datas dos commits, é que a varredura foi versionada antes de o TabFM entrar no repositório, e ela não foi refeita. É um limite: a tela vale para o TabPFN, e eu não a estendo ao TabFM. *Âncora: cap. 4, seção 4.3; a explicação é inferência minha.*
- **(A29)** Então os foundation models só servem para tabelas pequenas? **R:** Os dados não dizem isso. Esta tela é de fatias pequenas dentro de datasets grandes, com um modelo só. A hipótese de que a vantagem encolheria com o tamanho foi registrada e foi refutada pelo critério registrado, ρ ≥ 0: os dados não mostram a vantagem encolhendo, e não mostram crescendo. *Âncora: cap. 4, seções 4.3 e 4.5.*
### [Cuidado]
- Não diga "o TabPFN é o melhor com poucos dados" sem o recorte. Diga "nos cinco datasets varridos, entre seis modelos, na média dos tamanhos até quatro mil linhas".

## c4 · c4-recall · L1 · R
### [Tela]
"Mesma acurácia de classificação, detecção dez vezes maior." amazon_employee · acurácias 0,943 a 0,949 · recall da minoria: 0,032 (XGBoost) · 0,214 (TabPFN) · 0,298 (TabFM) · precisão 0,706 (XGBoost) contra 0,621 (TabFM). Legenda: a cada 100 pedidos que deveria negar, o XGBoost detecta 3.
### [Fala]
Este exemplo mostra o que a acurácia esconde. No amazon_employee, só 5,8% dos pedidos de acesso deveriam ser negados, então quem aprova quase tudo acerta quase sempre. As acurácias dos três modelos vão de 0,943 a 0,949, quase iguais. O recall, a fração dos casos da classe rara que o modelo encontra, conta outra história. No limiar padrão de 0,5, o corte que transforma probabilidade em decisão, o XGBoost detecta 3 de cada 100 pedidos que deveria negar. Vejam os outros dois.
### [Se perguntarem]
- **(A30)** Três em cem. Quantos casos são, em números absolutos? **R:** O hold-out do amazon_employee tem 6.554 linhas. Pela minha conta sobre as taxas, são cerca de 379 casos da classe minoritária, dos quais o XGBoost detecta cerca de 12, o TabPFN cerca de 81 e o TabFM cerca de 113. Essas contagens são derivadas das taxas publicadas, e não estão escritas na dissertação. *Âncora: cap. 4, seção 4.5; cap. 2, seção 2.1; contagens derivadas de `results/aggregated/secondary_metrics_holdout.csv`.*
### [Cuidado]
- Estes números não ordenam modelos. Diga "é uma ilustração no limiar padrão", e não "o XGBoost é pior no amazon".

## c4 · c4-recall · L2 · R
### [Tela]
Mesma tela. Legenda: "…o TabPFN, 21…".
### [Fala]
Na mesma tela, o TabPFN detecta 21 de cada 100, com recall de 0,214. A acurácia quase não se move, de 0,943 para 0,948. Um detalhe ajuda a entender: neste dataset a AUC do XGBoost é até um pouco maior que a do TabPFN, 0,840 contra 0,832. Ele ordena os casos um pouco melhor, mas quase nunca passa do corte de 0,5. Falta o terceiro modelo.
### [Se perguntarem]
- **(A30)** Como o XGBoost pode ter AUC maior que o TabPFN e recall sete vezes menor? **R:** Porque as duas métricas medem coisas diferentes. A AUC mede a ordenação, para todos os limiares ao mesmo tempo. O recall em 0,5 depende da escala das probabilidades, isto é, de onde elas caem em relação ao corte. O XGBoost ordena um pouco melhor, 0,840 contra 0,832, mas quase nunca dá mais de 0,5 de probabilidade à classe rara. Não há contradição. *Âncora: cap. 2, seção 2.1; cap. 4, seção 4.5; AUCs por modelo em `results/aggregated/test_results.csv`.*

## c4 · c4-recall · L3 · R
### [Tela]
Mesma tela. Legenda: "…e o TabFM, 30, ao preço de alguma precisão (0,621 contra 0,706). Onde o falso negativo é caro, essa é a diferença que importa."
### [Fala]
E o TabFM, o segundo foundation model do trabalho, detecta 30 de cada 100, com recall de 0,298. O preço é alguma precisão, a fração dos alertas que estavam certos: 0,621, contra 0,706 do XGBoost. Onde deixar passar um caso é o erro caro, essa é a diferença que importa, e a acurácia não a mostra. O título fala em dez vezes; a razão exata é 9,4. Este exemplo tem limites sérios, e eles estão na próxima tela.
### [Se perguntarem]
- **(A30)** Então o TabFM é melhor que o XGBoost no amazon_employee? **R:** Em AUC ele é, 0,860 contra 0,840, mas o exemplo do recall não é a prova disso, porque o limiar não foi otimizado. O que o exemplo autoriza dizer é mais modesto: onde o falso negativo é o erro caro, a acurácia de classificação pode esconder a diferença que importa. E ele não generaliza: em give_me_some_credit, com 6,7% de minoria, os três recalls diferem em menos de 0,02. *Âncora: cap. 4, seção 4.5.*
### [Cuidado]
- Não diga "dez vezes melhor". Diga "recall de 0,298 contra 0,032, cerca de nove vezes, no limiar padrão e neste dataset".

## c4 · c4-recall-lim · L1 · R
### [Tela]
"Limiar de 0,5 não otimizado. Medido em um dataset." A melhor AUC ali é do CatBoost (0,887); o XGBoost do exemplo tem 0,840 · em give_me_some_credit os três recalls diferem em menos de 0,02.
### [Fala]
Três limites. Primeiro, o limiar de 0,5 não foi otimizado: o corte pertence à aplicação, porque depende do custo de cada erro, e por isso nenhum desses números ordena modelos. Segundo, é um dataset só: em give_me_some_credit, também desbalanceado, os três recalls diferem em menos de 0,02. Terceiro, a melhor AUC ali é do CatBoost, 0,887, outro GBDT, cujo recall eu não medi; o XGBoost do exemplo tem 0,840. Fica a lição: escolher a métrica que a aplicação paga. Volto ao caminho principal, com as KANs.
### [Se perguntarem]
- **(A30)** Por que o limiar de 0,5 não foi otimizado? **R:** Porque o corte de decisão pertence à aplicação: depende de quanto custa cada tipo de erro. Otimizar exigiria um custo por erro, ou uma métrica alvo, e um conjunto de validação para escolher o corte, e isso não foi feito. Por isso o benchmark ordena modelos por AUC, que não usa limiar, e mostra o 0,5 só como ilustração, para três modelos. *Âncora: cap. 3, seção 3.6; cap. 4, seção 4.5.*
- **(A30)** O que mudaria com outro limiar? **R:** Mover o corte transfere erros de um tipo para o outro: um limiar menor para negar dá mais recall e menos precisão. Isso é conhecimento padrão da literatura, não resultado meu. Com cerca de 16 para um de desbalanceamento, o 0,5 é um ponto de operação muito conservador, e a diferença de recall entre os modelos pode encolher, sumir ou inverter em outro corte. Eu não medi isso; é uma limitação. *Âncora: cap. 2, seção 2.1; contexto da literatura: Fawcett (2006), "An introduction to ROC analysis", citado na dissertação.*
- **(A30)** Como a melhor AUC desse dataset pode ser de um GBDT, se o recall do GBDT é o pior? **R:** São dois GBDTs diferentes. A melhor AUC é do CatBoost, 0,887. O recall de 3% é do XGBoost, cuja AUC é 0,840, e o recall do CatBoost não foi medido, porque as métricas de limiar foram calculadas só para XGBoost, TabPFN e TabFM. A explicação candidata para a liderança do CatBoost, o tratamento nativo de categóricas de alta cardinalidade, é declarada na dissertação como não testada. *Âncora: cap. 4, seções 4.1 e 4.5; cap. 3, seção 3.6; AUCs em `results/aggregated/test_results.csv`.*
### [Cuidado]
- Não diga "a melhor AUC ali é de um GBDT" sem dizer qual. Diga "a melhor AUC é do CatBoost, 0,887; o recall de 0,032 é do XGBoost, que tem AUC de 0,840".
- Não diga "com outro limiar o XGBoost empataria". Diga "não medi o que acontece com outro limiar".

## c4 · c4-kan · L1 · P
### [Tela]
"As redes de Kolmogorov-Arnold ficam no terço de baixo, embora rápidas." KAN 11,0 · 12,0 · 9,8 · TabKAN 11,4 · 13,3 · 11,8 (binária · multiclasse · regressão) · latência 2,3 a 3,1 µs/linha · resultado negativo, reportado com o mesmo status.
### [Fala]
KAN é rede de Kolmogorov-Arnold: cada ligação, em vez de um peso, é uma pequena curva aprendida, e o neurônio só soma. Os artigos prometiam superar árvores, sem teste independente. O resultado é negativo: KAN e TabKAN ficam no terço de baixo entre 14, nas três tarefas. Rápidas, de 2,3 a 3,1 microssegundos por linha: falha o desempenho, não o custo. Há uma ressalva.
### [Se perguntarem]
- **(G22)** Qual é o papel exato da KAN na dissertação? Vocês mexeram muito nela? **R:** Ela entra na extensão de 2026 do benchmark, junto com o TabKAN e o TabFM, como um teste independente; é a contribuição 2. Os artigos originais prometiam superioridade, e a família não tinha sido medida contra árvores, redes e foundation models no mesmo protocolo. Eu não inventei nada na KAN: usei uma implementação pública com duas adaptações declaradas, e o TabKAN foi reimplementado a partir do artigo. Por isso o resultado fraco mistura método e implementação, e eu digo isso. *Âncora: cap. 1, seção 1.4; cap. 3, seção 3.3; cap. 4, seção 4.4.*
- **(G23)** Como funciona a KAN, e por que fazer um teste independente dela? **R:** Numa rede comum, cada ligação entre neurônios é um número, o peso, e cada neurônio aplica uma função fixa. A KAN inverte: cada ligação é uma pequena curva que a rede aprende, e o neurônio só soma o que chega. Por que testar? Porque as alegações eram fortes e a evidência, estreita. Segundo a revisão da dissertação, o artigo original mostrava problemas científicos, e não tabelas; o do TabKAN dizia superar o XGBoost em datasets pequenos e sem regressão; e a única avaliação independente em tabelas não tinha árvores na comparação e treinava só dez épocas. *Âncora: cap. 2, seções 2.2 e 2.7; o teorema de representação é contexto da literatura (Liu et al., 2025, "KAN: Kolmogorov-Arnold Networks").*
- **(G22)** A KAN é a última em todos os datasets? **R:** Não. O resultado negativo vem do agregado. Recalculando por dataset, o TabKAN é o terceiro de 14 em credit_g, e a KAN é a quinta em telco e a sexta em wine_quality. Mas em 12 dos 18 datasets a KAN fica entre o décimo primeiro e o décimo quarto lugar. Esses ranks por dataset são conta sobre o artefato, e não estão escritos na dissertação. *Âncora: cap. 4, seção 4.4; `results/aggregated/test_results.csv`.*
- **(G22)** Esse teste é novo? **R:** A dissertação delimita a novidade: até onde alcança a verificação datada, é o primeiro teste da família contra a grade completa de GBDTs, redes e foundation models num benchmark multicritério. Na comparação isolada de KAN contra MLP em tabelas, Poeta e colegas, em 2024, são anteriores. *Âncora: cap. 4, seção 4.4; cap. 2, seção 2.7.*
- **(apoio)** Quais são os ranks exatos, e o que é o TabKAN? **R:** A KAN tem ranks 11,0, 12,0 e 9,8 em binária, multiclasse e regressão; o TabKAN, a variante com polinômios de Chebyshev, 11,4, 13,3 e 11,8, entre 14 modelos. *Âncora: cap. 4, seção 4.4; cap. 3, seção 3.3.*
### [Cuidado]
- Não diga "a KAN não funciona" nem "a KAN é ruim". Diga "nestas implementações, sob este protocolo, a família fica no terço de baixo".
- Não diga "primeiro teste independente das KANs" sem a delimitação "contra a grade completa, até onde alcança a verificação datada".

## c4 · c4-kan-lim · L1 · P
### [Tela]
"TabKAN reimplementado e KAN adaptado neste trabalho, sob este protocolo. Um resultado fraco de um modelo reimplementado confunde método e implementação." Legenda: o XGBoost de referência do TabKAN parece subajustado (0,726 em credit_g, contra 0,767 aqui).
### [Fala]
O TabKAN foi reimplementado a partir do artigo, e a KAN tem duas adaptações declaradas. Resultado fraco de modelo reimplementado confunde método e implementação. A frase é estreita: as alegações não se reproduzem nas reimplementações deste trabalho, sob este protocolo. Um indício, na legenda: o XGBoost de referência do artigo parece subajustado. Explicação compatível, não testada. Fecho com o alcance do empate.
### [Se perguntarem]
- **(A31)** O XGBoost de referência do TabKAN parece subajustado. O que isso diz sobre os resultados originais das KANs? **R:** Diz pouco, e eu tomo cuidado para não dizer mais. O fato, como a dissertação o reporta, é que o artigo do TabKAN traz o XGBoost com 0,726 em credit_g, e o meu XGBoost ajustado chega a 0,767 no hold-out. Isso é compatível com uma linha de base fraca no artigo original, o que inflaria a vantagem das KANs, mas eu não testei essa explicação. As partições são diferentes, e o hold-out de credit_g tem 200 linhas, com intervalo de mais ou menos 0,07 de AUC. O que eu afirmo é mais estreito: nas minhas reimplementações, sob o meu protocolo, KAN e TabKAN ficam no terço de baixo nas três tarefas. *Âncora: cap. 2, seção 2.7; cap. 4, seção 4.4; cap. 3, seção 3.9; a comparação com o intervalo é inferência minha.*
- **(A31)** Como o senhor sabe que a sua reimplementação do TabKAN não está simplesmente errada? **R:** Há uma checagem de sanidade: a reimplementação chega a 0,914 de AUC em adult, compatível com os 0,905 que os autores reportam para a mesma variante, a ChebyKAN. Isso não elimina o risco, só o reduz, e é por isso que a ressalva fica na tela. Um detalhe do artefato ajuda: em credit_g, o TabKAN reimplementado tem 0,777, acima do meu XGBoost; com 200 linhas de teste isso não significa nada, mas mostra que o negativo vem do agregado. *Âncora: cap. 3, seções 3.3 e 3.9; o 0,777 vem de `results/aggregated/test_results.csv`.*
- **(N20)** A KAN que o senhor testou é a KAN do artigo? O que mudou? **R:** Não é idêntica, e a diferença está declarada. Usei uma implementação pública eficiente e fiz duas adaptações: uma normalização antes de cada camada e uma grade mais larga, porque dados padronizados caem em boa parte fora da grade original. O treino segue o das outras redes do benchmark, com AdamW e mini-lotes, e não o otimizador do artigo, e eu não usei o refinamento de grade durante o treino. A dissertação declara esses dois pontos também. Por isso o resultado é "nesta implementação, neste protocolo". *Âncora: cap. 3, seção 3.3; Apêndice A (espaço de busca); `src/models/kan_model.py`.*
- **(G23)** Por que não usar o pacote oficial do TabKAN? **R:** A dissertação diz que faltava um pacote maduro. O registro no código é mais específico: o pacote treina em lote cheio, sem parada antecipada, sem saída de probabilidades e sem regressão, então não cabia no protocolo comum. Reimplementar foi o preço de comparar todos na mesma régua. *Âncora: cap. 3, seção 3.3; `src/models/tabkan_model.py`.*
### [Cuidado]
- Não diga "o artigo do TabKAN está errado". Diga "as alegações não se reproduzem nas reimplementações deste trabalho, sob este protocolo".
- Não diga "o XGBoost deles estava mal ajustado" como fato. Diga "parece subajustado; é uma explicação compatível, não testada aqui".
- Os números do artigo original (0,726 no credit_g; 0,905 no adult, variante ChebyKAN) vêm da dissertação e foram conferidos na Tabela 2 do arXiv 2504.06559 em 08/12. Diga "como os autores reportam".

## c4 · c4-lim · L1 · P
### [Tela]
"O empate é da classificação binária. Multiclasse e regressão ficam descritivas." N = 10 · 3 · 5 · o que fica desta cena: um empate com critério declarado, e as exceções mapeadas.
### [Fala]
Fica desta cena um empate com critério declarado e exceções mapeadas, na classificação binária, com dez datasets. Na multiclasse são três e na regressão, cinco: ali os testes não têm poder, e os números são descrição. Quem lidera o empate é o TabPFN, que não foi treinado nessas tabelas. Como? É a próxima cena.
### [Se perguntarem]
- **(A26)** Em uma frase, o que o senhor conclui desta cena? **R:** No núcleo de onze modelos, com faixa de equivalência de um ponto de AUC, os três GBDTs são praticamente equivalentes ao TabPFN na classificação binária. São três de dez no critério estrito e oito de dez no leniente, e a conclusão enfraquece com raio de meio ponto. A máxima de que o boosting sempre vence não encontra, nesta geração, margem de acurácia que a sustente. *Âncora: cap. 4, seção 4.1.*
- **(A19)** Por que a regressão, com cinco datasets, fica só descritiva? **R:** Por aritmética. Com cinco datasets, o menor p bilateral que o teste de Wilcoxon pareado pode dar é 0,0625, acima de 5%. Nenhuma comparação consegue rejeitar ali, qualquer que seja o efeito. Na multiclasse, com três datasets, a análise fica no nível descritivo, e nenhuma conclusão central depende de significância nessas duas tarefas. *Âncora: cap. 4, seção 4.1; cap. 3, seção 3.7.*
### [Cuidado]
- Não diga "os modelos empatam" sem o recorte. Diga "empate na classificação binária, no núcleo de 11, com critério declarado".
- Não diga "o TabPFN nunca viu dados reais". O classificador padrão foi afinado pelo fabricante em tabelas reais; diga "não foi treinado nestas tabelas por mim" e deixe a ressalva para a cena 5.

---

# Cena 5: A virada, aprender sem treinar

> Tempo do caminho principal: 4,0 min · 9 paradas principais · 8 de reserva (2 novas)
> Ideia da cena em uma frase: o líder do empate não treina na tabela; ele chega pré-treinado em tabelas sintéticas e prevê olhando a tabela inteira como contexto, e a dissertação mede o resultado desse mecanismo, não o testa.
> De onde venho e para onde vou: venho da cena 4, em que o TabPFN liderou o empate sem nenhum ajuste por dataset, e vou para a cena 6, que mostra o que a geração de 2026, com o TabFM, muda na grade completa.

## c5 · c5-cap · L1 · P
### [Tela]
Cartela da cena: "CENA 5 · A virada: aprender sem treinar · Como um modelo que nunca viu a sua tabela pode liderar nela?".
### [Fala]
O líder do empate, o TabPFN, não teve nenhum ajuste nos meus dados. Estranho: todo modelo até aqui aprende com a tabela que recebe. A pergunta desta cena: como um modelo que nunca viu a sua tabela consegue prever nela? Respondo em três partes: o que ele faz ao prever, de onde veio o que ele sabe, e o que posso afirmar.

## c5 · c5-classico · L1 · R
### [Tela]
Esquema: "tabela de treino → modelo treinando… → ŷ".
### [Fala]
Um modelo clássico, como o XGBoost ou uma rede neural, é treinado de novo para cada tabela. Ele recebe as linhas rotuladas, ajusta os próprios parâmetros a elas, e só depois prevê. Se a tabela muda, o treino recomeça. Guardem esse desenho, porque o próximo quebra exatamente esse passo.
### [Se perguntarem]
- **(A32)** O que é aprendizado em contexto, e em que difere do ajuste fino? **R:** Num modelo clássico eu entrego a tabela e ele ajusta os parâmetros a ela. No aprendizado em contexto o modelo já chega treinado: eu entrego, numa única entrada, a tabela rotulada e a linha que quero prever, e ele devolve a previsão numa passagem, com os pesos congelados. No ajuste fino, ao contrário, os pesos mudam com os meus dados. *Âncora: cap. 2, seção 2.2.3; cap. 3, seção 3.3.*

## c5 · c5-icl · L1 · P
### [Tela]
Esquema: "tabela inteira + linha nova → modelo pronto, pesos congelados → ŷ", com a legenda "uma passagem · os pesos não mudam".
### [Fala]
Um foundation model tabular, ou modelo de base para tabelas, não treina na minha tabela. Eu entrego a tabela rotulada inteira e a linha nova juntas, como contexto, e ele devolve a previsão numa passagem, com os pesos congelados. Isso se chama aprendizado em contexto. Num exemplo inventado: dou cem casas com preço e uma sem; ele lê as cem e responde a centésima primeira. Mas o que ele sabe veio de algum lugar.
### [Se perguntarem]
- **(A32)** Isso não é só um vizinho mais próximo, o kNN? **R:** Tem uma coisa em comum: os dados de treino precisam estar presentes na hora de prever. A diferença é que o kNN usa uma distância fixa, escolhida por mim, para decidir o que é parecido. No foundation model, a regra do que conta como parecido foi aprendida no pré-treino, em tabelas sintéticas. A comparação com o kNN é leitura minha, não está na dissertação. *Âncora: cap. 2, seção 2.2.3; comparação com kNN: inferência.*
- **(A32)** Se os dados viajam com o modelo, isso tem custo? **R:** Tem, e é estrutural: cada previsão processa o contexto, então o custo de servir cresce com o tamanho da tabela. É o preço que a cena 7 mede. *Âncora: cap. 2, seção 2.2.3.*

## c5 · c5-fab · L1 · P
### [Tela]
Esquema da fábrica: "grafo → tabela → contexto e consulta → prevê e ajusta", contador "tabela sintética nº 1" e a perda $\mathcal{L}(\theta) = \mathbb{E}[-\log q_\theta(y \mid \mathbf{x}, D)]$.
### [Fala]
O aprendizado aconteceu antes, uma vez só, no pré-treino. Os autores geraram milhões de tabelas sintéticas. Em cada uma, o modelo vê parte das linhas com rótulo, tenta prever o rótulo escondido das outras e ajusta os pesos para errar menos. A fórmula na tela resume isso. Assim ele aprendeu a aprender com uma tabela nova.
### [Se perguntarem]
- **(A33)** O que é uma PFN? **R:** PFN quer dizer rede ajustada a um prior. É uma rede treinada em milhões de tabelas sorteadas de uma distribuição de mecanismos geradores, o prior. Em cada tabela ela vê parte das linhas rotuladas e prevê as outras. É esse treino que a fórmula da tela resume. *Âncora: cap. 2, seção 2.2.3.*

## c5 · c5-prior · L1 · R
### [Tela]
"no TabPFN, as tabelas sintéticas saem de grafos causais aleatórios".
### [Fala]
No TabPFN, cada tabela sintética nasce de um grafo causal sorteado: algumas variáveis causam outras por funções aleatórias, com ruído; algumas viram colunas e uma vira o alvo. Esse gerador é o prior: ele define que mundos o modelo considera plausíveis. A aposta dos autores é que tabelas reais nascem de processos parecidos. É uma hipótese deles, e eu não a testo.
### [Se perguntarem]
- **(A34)** Por que grafos causais seriam um bom prior para tabelas reais? **R:** Porque tabelas reais costumam ter colunas que dependem umas das outras, relações não lineares e ruído, e um grafo causal com funções aleatórias produz exatamente isso. Essa é a justificativa dos autores, não minha. O que eu posso dizer vem dos dados: esse viés serve a alguns datasets e não a outros, e as hipóteses de mecanismo que eu registrei, na maioria, foram refutadas pelos critérios registrados. *Âncora: cap. 2, seção 2.2.3; cap. 4, seção 4.5; contexto: Hollmann et al. (2025).*

## c5 · c5-posterior · L1 · R
### [Tela]
A fórmula $p(y \mid \mathbf{x}, D) = \int p(y \mid \mathbf{x}, \phi)\, p(\phi \mid D)\, \mathrm{d}\phi$ e a frase "somar todos os mecanismos é intratável; a rede aprendeu a aproximar a soma de uma vez".
### [Fala]
Por trás disso há uma leitura bayesiana. A pergunta ideal seria: entre todos os mecanismos que poderiam ter gerado esta tabela, quais a explicam bem, e o que cada um prevê para a linha nova? A fórmula soma as previsões de todos os mecanismos, pesadas pelo quanto explicam os dados. Fazer essa soma de verdade é intratável. Segundo os autores, a rede aprendeu a aproximá-la numa passagem só.
### [Se perguntarem]
- **(A33)** O que o resultado de Müller et al. (2022) garante? E se a tabela real fugir do prior? **R:** Ele diz que minimizar a perda do pré-treino leva a rede a aproximar a preditiva posterior bayesiana, a previsão que pesa todos os mecanismos pelo quanto explicam os dados. Mas é a posterior daquele prior sintético. Se a tabela real não se parece com nada que o prior gera, a garantia não diz nada. A dissertação cita ainda a leitura frequentista de Nagler (2023) do mesmo objeto. *Âncora: cap. 2, seção 2.2.3.*

## c5 · c5-atencao · L1 · R
### [Tela]
"embaralhe o contexto: a previsão não muda" e "a linha nova consulta as linhas rotuladas; o que conta como 'parecido' foi aprendido no pré-treino".
### [Fala]
Mecanicamente, os dois modelos são Transformers, redes construídas sobre atenção. A linha nova consulta as linhas rotuladas e dá mais peso às que lhe parecem relevantes. O critério de relevância foi aprendido no pré-treino, não nesta tabela. Como o contexto é um conjunto, embaralhar a ordem das linhas não deveria mudar a previsão. Essa propriedade vem dos artigos dos autores; eu não a medi.
### [Se perguntarem]
- **(A35)** O que a dissertação sustenta sobre a arquitetura? **R:** Pouco, de propósito, porque eu avalio os modelos prontos. Está no texto que os dois são Transformers de aprendizado em contexto, que o TabFM tem um desenho híbrido em três etapas (atenção entre colunas, compressão de cada linha e um Transformer de contexto) e que, em regressão, o TabPFN devolve um histograma. A invariância à ordem das linhas e a atenção em duas direções do TabPFN vêm dos artigos dos autores; eu não inspecionei atenção nem embaralhei contextos. *Âncora: cap. 2, seção 2.2.3; contexto: Hollmann et al. (2025).*
### [Cuidado]
- Não diga "eu mostrei que a previsão não muda com a ordem". Diga "por construção, segundo os autores; não foi medido aqui".

## c5 · c5-saida · L1 · P
### [Tela]
"TabPFN: distribuição · TabFM: um escalar · essa assimetria decide quem será o professor, na cena 9".
### [Fala]
Agora, a diferença entre os dois que importa daqui em diante. Em regressão, quando o alvo é um número, o TabPFN devolve uma distribuição inteira, um histograma de valores possíveis, do qual leio o valor típico e uma faixa provável. O TabFM devolve um número só. A destilação, na cena 9, precisa de um professor que diga também a incerteza: só o TabPFN faz isso. Vejam os dois lado a lado.
### [Se perguntarem]
- **(N24)** Então o TabFM é melhor que o TabPFN? **R:** Em rank médio, sim, nas três tarefas, mas a margem é pequena, menos de um ponto de AUC em média nos binários, e a posterior bayesiana fica dividida entre superioridade e equivalência. Em regressão, só o TabPFN entrega distribuição, e por isso ele é o professor. E o TabFM custa cerca de seis vezes mais latência em adult. Volto a isso na cena 6. *Âncora: cap. 4, seções 4.2 e 4.4; cap. 2, seção 2.2.3.*

## c5 · c5-tabela · L1 · P
### [Tela]
Tabela lado a lado, TabPFN (v2.5) e TabFM (v1.0.1): papel (núcleo e professor; extensão de 2026 e líder de rank), saída em regressão (histograma; escalar), contexto (50.000 linhas; pré-treinado com contextos de até 16.384 linhas), classes (no máximo 10 nos dois; o helena, com 100, excede), ajuste por dataset (nenhum), publicação (v2 na Nature e v2.5 em relatório; relatório sem revisão por pares), licença (não comerciais).
### [Fala]
Os dois entram zero-shot, sem nenhum ajuste por dataset. O contexto vai até cinquenta mil linhas; acima disso, o modelo vê uma amostra. Os dois aceitam no máximo dez classes, e por isso o helena, com cem, fica de fora: a exclusão estrutural. As licenças são não comerciais, e o TabFM só tem relatório técnico, sem revisão por pares. Esses limites voltam na cena 8.
### [Se perguntarem]
- **(G02)** Não dá para rodar o helena? **R:** Não na forma nativa. O helena tem cem classes, e o TabPFN 2.5 e o TabFM 1.0.1 foram pré-treinados com problemas de até dez; as bibliotecas recusam mais do que isso. Está na tela de reserva seguinte. *Âncora: cap. 2, seção 2.2.3; cap. 3, seção 3.3.*
- **(A36)** O que acontece com tabelas maiores que o contexto? **R:** São dois números diferentes. Cinquenta mil é o teto de linhas que cada passagem recebe, igual para os dois e fixado antes de qualquer resultado; acima disso o modelo vê uma subamostra aleatória. Pela conta sobre os artefatos, isso acontece em seis dos dezessete datasets em que eles rodam. Já 16.384 é o maior contexto que o TabFM viu no pré-treino; acima disso ele precisa generalizar. Eu esperava que a vantagem caísse nos datasets grandes; a hipótese foi refutada pelo critério registrado, e os dados não mostram essa queda. *Âncora: cap. 3, seção 3.3; cap. 2, seção 2.2.3; cap. 4, seção 4.5; a contagem de seis datasets, para o TabPFN, está no cap. 3, seção 3.3.*
- **(N21)** O limite de dez classes vira regra de decisão? E o de linhas? **R:** O de classes vira, sim: no arcabouço, mais de dez classes exclui os foundation models. O de linhas não exclui: o modelo roda sobre um contexto subamostrado, com perda possível de informação. Uma coisa o modelo não aceita; a outra ele aceita com custo. *Âncora: cap. 5, seção 5.5; cap. 7.*
- **(A35)** A tabela diz "histograma": de onde vêm os quantis? **R:** O TabPFN devolve, em regressão, uma distribuição em barras sobre os valores possíveis; os quantis, como a mediana ou o percentil 90, são lidos dessa distribuição. É isso que o aluno aprende a imitar na cena 9. *Âncora: cap. 2, seção 2.2.3; cap. 6.*

## c5 · c5-r-classes · L1 · R · NOVA
### [Tela]
"helena: limite nativo, não impossibilidade". TabPFN-2.5 e TabFM v1.0.1 aceitam no máximo 10 classes; o helena tem 100 · o limite vem do pré-treino das versões usadas · existe extensão oficial do TabPFN (ManyClassClassifier); não foi usada · o teste é do modelo na forma nativa, zero-shot; a célula não é imputada.
### [Fala]
Esta é a resposta completa sobre o helena. Os dois modelos foram pré-treinados com problemas de até dez classes, e o helena tem cem. A dissertação é precisa: limite nativo não é impossibilidade. Para o TabPFN existe uma extensão oficial que decompõe o problema em vários pedaços de até dez classes. Eu não a usei, porque o que está sob teste é o modelo como ele se apresenta, zero-shot. E deixar a célula vazia mostra uma restrição real de quem vai decidir.
### [Se perguntarem]
- **(G02)** Por que não usar a extensão para muitas classes? **R:** Porque mudaria o objeto do teste. A alegação é que o modelo funciona sem ajuste e sem camadas extras; com a extensão, eu estaria avaliando outro sistema. E manter a ausência é informativo: quem tiver mais de dez classes precisa saber que, na forma nativa, esses modelos saem da escolha. *Âncora: cap. 3, seção 3.9.*
- **(G03)** O que exatamente limita as classes? **R:** O pré-treino só gerou problemas com até dez classes, então o modelo não aprendeu a lidar com mais do que isso, e as bibliotecas recusam. No TabFM o limite aparece tanto na entrada do rótulo quanto na saída. Por isso eu não digo "a arquitetura não comporta"; digo "o limite vem do pré-treino das versões usadas". *Âncora: cap. 2, seção 2.2.3; leitura do código das bibliotecas fixadas.*
- **(N01)** Por que manter o helena no benchmark, se dois modelos não rodam nele? **R:** Porque tirá-lo esconderia uma restrição real. Ele mede os outros doze modelos normalmente, e a ausência dos dois é informação para a decisão. A dissertação declara as duas exclusões e conta 250 de 252 células, sem imputar nada. *Âncora: cap. 4, introdução; cap. 3, seção 3.3.*
### [Cuidado]
- Não diga "a arquitetura não comporta 100 classes". Diga "o limite vem do pré-treino; existe extensão oficial para o TabPFN, que eu não usei de propósito".

## c5 · c5-ens · L1 · R
### [Tela]
"Na prática, o modelo roda várias vezes e tira a média": ensemble de inferência com 8 membros no benchmark, o padrão do TabPFN, espelhado no TabFM (cujo padrão é 32); acima de 50 mil linhas de treino, o TabPFN usa 4 subamostras de 8.
### [Fala]
Um detalhe prático. O foundation model não prevê uma vez só: roda várias vezes sobre versões perturbadas da mesma tabela, por exemplo com as colunas em outra ordem, e tira a média. Isso reduz a sensibilidade a detalhes arbitrários. Usei oito membros, o padrão do TabPFN, e espelhei no TabFM para compará-los na mesma condição e conter o custo. Cada membro multiplica a latência, e isso volta na cena 7.
### [Se perguntarem]
- **(A37)** Por que oito, e não os 32 do TabFM? **R:** Por dois motivos declarados: comparar os dois na mesma condição e conter o custo, porque cada membro multiplica a latência. É uma política fixada antes dos resultados, não ajustada aos dados. O efeito de usar 32 no ranking eu não medi no benchmark. *Âncora: cap. 3, seção 3.3; cap. 2, seção 2.2.3.*
- **(N22)** Nos datasets com mais de cinquenta mil linhas, são oito passagens ou mais? **R:** Para o TabPFN, são mais. Acima de cinquenta mil linhas de treino, o código sorteia quatro subamostras de cinquenta mil e roda um modelo de oito membros em cada uma: trinta e duas passagens, em seis datasets: covertype, give_me_some_credit, higgs, jannis e year_prediction em todos os ajustes, e cardiovascular_disease só no ajuste final. A dissertação explica isso junto da política de oito membros. A latência de referência, medida em adult, não é afetada, porque adult tem menos de cinquenta mil linhas de treino. *Âncora: cap. 3, seção 3.3; `src/models/tabpfn_model.py`.*
### [Cuidado]
- Não diga "cada predição roda oito vezes, sempre". Diga "oito membros por modelo; acima de cinquenta mil linhas, o TabPFN usa quatro subamostras de oito".

## c5 · c5-lit · L1 · R
### [Tela]
"Os foundation models tabulares, na literatura": TabPFN v2 (Nature) → v2.5 → 3 e 3.5 · TabICL · TabFlex · MotherNet · TabFM (Google, junho de 2026), o paradigma reproduzido por outro laboratório, com números públicos só do proponente · ScoringBench (2026, 101 datasets de regressão) · lacuna atacada aqui: comparação neutra TabPFN × TabFM sob protocolo idêntico · [cap. 2, seção 2.7].
### [Fala]
Na literatura, essa família cresceu rápido: do TabPFN v2, publicado na Nature, às versões 2.5, 3 e 3.5, e a outros modelos como o TabICL e o MotherNet. O TabFM, do Google, de junho de 2026, reproduz o paradigma em outro laboratório, mas os números públicos dele vinham só de quem o propôs. A minha lacuna aqui é simples: comparar TabPFN e TabFM sob o mesmo protocolo, feito por alguém de fora.
### [Se perguntarem]
- **(A91)** O TabPFN-3 já existia. Por que não entrou? **R:** O TabPFN-3 e o TabICLv2 são anteriores ao fechamento do elenco, e a dissertação declara isso como limitação; o TabPFN-3.5 é posterior. O elenco foi fechado em julho e não foi reaberto. *Âncora: cap. 7; cap. 2, seção 2.7.*
### [Cuidado]
- Não diga "o TabFM foi validado". Diga "o relatório do TabFM não tem revisão por pares; a minha medição é independente".
- O TabICL só aparece na literatura; os foundation models do benchmark são o TabPFN 2.5 e o TabFM 1.0.1.

## c5 · c5-ckpt · L1 · P
### [Tela]
"Zero-shot, com uma ressalva de pré-treino": o classificador padrão do TabPFN v2.5 é afinado em 43 conjuntos reais, entre eles o higgs · com o checkpoint só sintético nos 12 conjuntos de classificação, a AUC muda de −0,0051 a +0,0002; no higgs, 0,8113 contra 0,8111 · o regressor padrão é sintético puro; o TabFM declara pré-treino só sintético · [cap. 3, seção 3.9].
### [Fala]
Agora uma ressalva que eu mesmo descobri. O classificador padrão do TabPFN 2.5 foi afinado pelo fabricante em quarenta e três tabelas reais, e uma delas, o higgs, está no meu benchmark. Repeti a medida com a versão só sintética, nos doze datasets de classificação. A AUC mudou no máximo cinco milésimos, e no higgs ficou praticamente igual. Não há sinal de memorização. Restam três ressalvas.
### [Se perguntarem]
- **(A38)** Por que isso não invalida o benchmark? **R:** Por três razões medidas. Trocar o checkpoint muda a AUC entre menos 0,0051 e mais 0,0002, com mediana de menos 0,0002. No higgs, o sintético foi até um pouco melhor. E as conclusões centrais não passam por esse checkpoint: o líder da grade completa é o TabFM, que declara pré-treino só sintético, e a destilação usa o regressor do TabPFN, também sintético. *Âncora: cap. 3, seção 3.9.*
- **(N23)** O empate do núcleo foi refeito com o checkpoint sintético? **R:** Não, e isso é um limite. Tenho a medida da diferença: dois décimos de milésimo na mediana e cinco milésimos nos piores casos, contra uma faixa de equivalência de dez milésimos. A troca não deve mover os três GBDTs; para o MLP, que passa por pouco no critério leniente, eu não sei dizer sem refazer a conta. *Âncora: cap. 3, seção 3.9; a leitura sobre o empate é inferência.*
- **(apoio)** O hold-out não protege contra esse afinamento em tabelas reais? **R:** Não protege. O hold-out separa linhas dentro do meu benchmark; o afinamento do fabricante foi feito antes e fora dele. Por isso repeti a medida com o checkpoint treinado só em dados sintéticos. *Âncora: cap. 3, seção 3.9.*
### [Cuidado]
- Não diga "o checkpoint não viu dados reais". Diga "o classificador padrão foi afinado em 43 tabelas reais; medi o efeito trocando o checkpoint".

## c5 · c5-r-justo · L1 · R · NOVA
### [Tela]
"Zero-shot contra modelos ajustados: justo em quê?" igual para todos: dados, partição, hold-out e métrica · assimétrico: 100, 25 e 0 tentativas de ajuste por dataset · assimétrico: pré-treino só do lado dos foundation models · declarado e medido, não equalizado.
### [Fala]
A banca pode perguntar se é justo comparar um modelo sem ajuste com modelos ajustados. É justo num sentido preciso. Iguais para os catorze: dados, partição, hold-out e métrica. Diferentes de propósito: cem tentativas de ajuste para os GBDTs, vinte e cinco para as redes, nenhuma para os foundation models, que entram como alegam funcionar. A assimetria corre nos dois sentidos, porque eles carregam um pré-treino que os outros não têm. Eu comparo o que um praticante obtém de cada modelo usado como prescrito.
### [Se perguntarem]
- **(A39)** A comparação é justa? **R:** É paridade de condições com assimetrias declaradas e medidas, não equalização. O zero-shot é a própria alegação sob teste, então dar ajuste aos foundation models mudaria a pergunta. E eles não têm busca de hiperparâmetros, mas têm um pré-treino enorme. A expressão "comparação de uso" é minha leitura; os fatos estão na metodologia. *Âncora: cap. 3, seções 3.1, 3.3 e 3.4; a formulação é inferência.*
- **(A16)** O orçamento de ajuste é desigual entre GBDTs e redes. Isso não favorece alguém? **R:** Em número de configurações testadas, cem contra vinte e cinco favorece os GBDTs. Em tempo de busca, as redes gastam muito mais por tentativa, cerca de cinquenta e sete vezes medido, então, na mediana entre conjuntos, o viés residual em tempo favorece o deep learning; mesmo assim, nenhuma rede supera o melhor GBDT na colocação média da classificação binária. A explicação completa está na cena 3. *Âncora: cap. 3, seção 3.4.*

## c5 · c5-lim1 · L1 · P
### [Tela]
"Essa explicação é dos autores dos modelos."
### [Fala]
Primeira ressalva. Prior, grafos causais e posterior bayesiana: tudo isso é a explicação dos autores desses modelos. A dissertação não a testa. Uso essa explicação para que a banca entenda o que o modelo faz, não como resultado meu.
### [Se perguntarem]
- **(A33)** Então a dissertação não sustenta o mecanismo? **R:** Não. Ela sustenta o resultado: sob protocolo idêntico, esses modelos lideram. O porquê é dos autores, e as hipóteses de mecanismo que eu registrei, na maioria, foram refutadas pelos critérios registrados. *Âncora: cap. 4, seções 4.4 e 4.5.*

## c5 · c5-lim2 · L1 · P
### [Tela]
"A aproximação vale sob aquele prior."
### [Fala]
Segunda ressalva. Mesmo na leitura dos autores, a garantia vale sob aquele prior sintético: o modelo aproxima a resposta bayesiana para tabelas parecidas com as que o gerador produz. Para uma tabela real qualquer, só a medição diz se funciona.

## c5 · c5-lim3 · L1 · P
### [Tela]
"A dissertação mede o resultado. Não testa o mecanismo."
### [Fala]
Terceira ressalva, que resume as outras. Eu meço o resultado, sob protocolo idêntico para os catorze modelos. O mecanismo fica em aberto. Registrei hipóteses sobre por que esses modelos ganham, e a próxima cena mostra o que os testes devolveram, com a geração de 2026.
### [Cuidado]
- Não diga "o modelo faz inferência bayesiana sobre a sua tabela". Diga "segundo os autores, ele aproxima a preditiva posterior sob o prior sintético; eu meço o resultado".

---

# Cena 6: Os números da virada

> Tempo do caminho principal: 3,3 min · 7 paradas principais · 8 de reserva
> Ideia da cena em uma frase: na grade completa de 14 modelos, o TabFM lidera com regularidade e tamanho de efeito, mas os testes não o separam dos outros, e por instância a vantagem é uma franja pequena, com derrotas reais e sem mecanismo confirmado.
> De onde venho e para onde vou: venho da cena 5, que explicou como um modelo sem treino na tabela consegue prever, e vou para a cena 7, que pergunta quanto custa servir esse líder.

## c6 · c6-cap · L1 · P
### [Tela]
Cartela da cena: "CENA 6 · Os números da virada · O que a geração de 2026 muda na grade completa?".
### [Fala]
Até aqui falei do núcleo de onze modelos. Em 2026 estendi o benchmark para catorze: entraram o TabFM, do Google, e dois modelos recentes de deep learning. A pergunta da cena: o que muda na grade completa? Mostro o que favorece o TabFM, no mesmo fôlego o que os testes não afirmam, e depois o que aparece linha por linha.

## c6 · c6-ranks · L1 · P
### [Tela]
"2,7 · 1,00 · 1,2": rank médio do TabFM em binária, multiclasse e regressão. TabPFN em seguida: 4,2, 2,50 e 3,0 (multiclasse sobre os dois datasets em que operam). No fundo: TabNet (11,8, 11,7 e 11,4).
### [Fala]
O rank médio é a posição média de cada modelo entre os catorze, dataset a dataset. Sem nenhum ajuste por dataset, o TabFM lidera nas três tarefas, e o TabPFN vem logo atrás. Uma ressalva já aqui: o 1,00 da multiclasse vem de dois datasets só, porque no helena os foundation models não rodam. É descrição, não teste.
### [Se perguntarem]
- **(A40)** Rank de 1,00 em multiclasse com dois datasets: o que isso vale? **R:** Vale como descrição, e nada além disso. Quer dizer que o TabFM foi o primeiro nos dois datasets multiclasse em que roda, covertype e jannis. Com dois datasets não existe teste possível, e a dissertação diz isso onde o número aparece. O que dá conteúdo ao número é a margem, que está na reserva seguinte. *Âncora: cap. 4, seção 4.4.*
- **(N24)** Então o TabFM é melhor que o TabPFN? **R:** Em rank médio, sim, nas três tarefas, e nos dez binários o TabFM tem AUC maior em nove. Mas a margem é pequena, em média menos de um ponto de AUC, com tamanho de efeito de 0,55, e a posterior bayesiana fica dividida entre superioridade e equivalência. O único binário em que o TabPFN vence é o telco, onde o TabFM é prejudicado pelo pré-processamento. Em regressão, só o TabPFN entrega distribuição. *Âncora: cap. 4, seções 4.2 e 4.4; a comparação direta nos binários é recálculo sobre `results/aggregated/cohens_d_binary.csv`.*
- **(apoio)** Quais são os ranks na tela? **R:** O TabFM tem 2,7 na binária, 1,00 na multiclasse e 1,2 na regressão; o TabPFN, 4,2, 2,50 e 3,0, a multiclasse sobre os dois datasets em que operam. No fundo, o TabNet, com 11,8, 11,7 e 11,4. *Âncora: cap. 4, seção 4.4.*

## c6 · c6-figranks · L1 · R
### [Tela]
A figura da dissertação: ranks médios por tarefa, grade completa de 14.
### [Fala]
Esta é a figura da dissertação, inteira. Em cada tarefa, os modelos estão ordenados pelo rank médio. Os foundation models aparecem à frente nas três tarefas, e no fundo ficam TabNet, KAN e TabKAN. A figura mostra posição, não separação; é isso que as próximas paradas tratam.

## c6 · c6-1318 · L1 · P
### [Tela]
"13 de 18 · melhor modelo · (roda em 17)".
### [Fala]
Mais concreto: o TabFM é o melhor modelo em treze dos dezoito datasets. Mantenho o denominador em dezoito para não esconder o helena, onde ele nem entra. Mas cada dataset é medido uma vez, num único hold-out, e algumas vitórias são por milésimos. Leio esse número como regularidade, não como treze vitórias significativas. E os testes?
### [Se perguntarem]
- **(A41)** Como se chega a "13 de 18, roda em 17"? **R:** São dezoito datasets; o TabFM roda em dezessete, porque o helena tem cem classes e o limite dele é dez. Em treze ele tem a melhor métrica primária entre os catorze: sete binários, dois multiclasse e quatro de regressão. É uma contagem de vitórias num único hold-out, então eu a leio como consistência, e não como treze vitórias significativas. *Âncora: cap. 4, seção 4.4.*
- **(N25)** Quantas das treze vitórias são por margem menor que o ruído de um hold-out? **R:** Algumas. Em adult, o TabFM vence o XGBoost por dois milésimos de AUC, e o intervalo de confiança da AUC ali tem meia-largura de cinco milésimos; em cardiovascular e give_me_some_credit as margens também são de milésimos. Em outros a folga é grande: dois pontos de AUC em higgs e em phoneme. Por isso a dissertação não conclui nada de um dataset isolado; a inferência é sobre ranks agregados. *Âncora: cap. 3, seção 3.9; cap. 4, seção 4.2; as margens são recálculo sobre `results/aggregated/test_results.csv`.*
### [Cuidado]
- Não diga "venceu em 13 datasets" como se fossem 13 vitórias significativas. Diga "melhor métrica em 13 de 18, num hold-out por dataset".

## c6 · c6-multi · L1 · R
### [Tela]
"Multiclasse, onde a margem é mais visível": log-loss do TabFM e do segundo colocado. covertype 0,0966 contra 0,1644 (TabPFN); jannis 0,5709 contra 0,6572 (TabM). Limite: covertype subamostrado a 100.000; o que os modelos ajustados fariam no dataset completo não foi medido.
### [Fala]
Na multiclasse a margem é mais visível. A log-loss mede o quanto a probabilidade dada à classe certa foi baixa; menor é melhor. Em covertype, o TabFM fica em 0,097 contra 0,164 do TabPFN. Em jannis, 0,571 contra 0,657 do TabM. Duas ressalvas: são dois datasets, e o covertype foi subamostrado a cem mil linhas, então eu não sei o que os modelos ajustados fariam com o dataset inteiro.
### [Se perguntarem]
- **(N29)** Na multiclasse, "discordar" e "só um acerta" são a mesma coisa? **R:** Não. Com mais de duas classes, os dois modelos podem dar respostas diferentes e errar ambos. No jannis, o XGBoost e o TabFM discordam em 14,6% das linhas, mas só em 13,2% exatamente um deles acerta. O McNemar e o saldo por mil usam só as linhas em que exatamente um acerta. *Âncora: cap. 4, seção 4.5; os 13,2% são recálculo sobre os artefatos da análise de complementaridade.*

## c6 · c6-lim1 · L1 · P
### [Tela]
"O outro lado: os testes não separam essa liderança. CD = 6,27 · Wilcoxon com Holm: nenhum par rejeitado".
### [Fala]
O outro lado, no mesmo fôlego. Com catorze modelos e dez datasets binários, a diferença crítica do Nemenyi é de 6,27 posições, quase metade do eixo. O TabFM não fica separado de ninguém do topo, e o Wilcoxon par a par, com correção de Holm, não rejeita nenhum par. Liderança não é separação estatística: com dez datasets, esses testes têm pouco poder.
### [Se perguntarem]
- **(A42)** Com CD de 6,27 e nenhum par rejeitado, por que chamar de "virada"? **R:** Porque o que muda é quem lidera e com que regularidade, e eu não chamo isso de separação. A frase que eu defendo é: um líder consistente que testes de baixo poder não confirmam como separado. O que sustenta a palavra está na próxima parada. *Âncora: cap. 4, seção 4.4.*
- **(N17)** Se nenhum par é rejeitado, os testes par a par servem para quê? **R:** Com dez datasets e a correção de Holm sobre 91 pares, o menor p ajustado possível é cerca de 0,18; rejeitar era aritmeticamente impossível. Por isso a dissertação não apoia a conclusão nesses testes, e sim em consistência, tamanho de efeito e na análise bayesiana. A dissertação escreve essa conta: 91 vezes o menor p bilateral exato, 2 sobre 1.024, dá cerca de 0,178. *Âncora: cap. 3, seção 3.7; cap. 4, seção 4.4.*
### [Cuidado]
- Não diga "o TabFM é significativamente melhor". Diga "lidera em rank e em regularidade; os testes não o separam".

## c6 · c6-sust · L1 · P
### [Tela]
"O que sustenta a liderança: consistência e tamanho de efeito · 13 vitórias em 18 · d = 0,68 contra o XGBoost · posterior: 0,67 superioridade, 0,33 equivalência".
### [Fala]
Então o que sustenta a palavra virada? Três medidas. Consistência: treze de dezoito. Tamanho de efeito: d de 0,68 contra o XGBoost, quando o TabPFN tinha 0,28 no núcleo. E a análise bayesiana: 0,67 de superioridade prática e 0,33 de equivalência. Dois terços não é certeza, e esse número depende da faixa de equivalência de um ponto de AUC.
### [Se perguntarem]
- **(N26)** A posterior de 0,67 depende do raio da ROPE? **R:** Depende, e muito. A dissertação reporta a sensibilidade ao raio para o empate do núcleo, não para este par. Refazendo a conta com a função do repositório, com raio de meio ponto de AUC a superioridade sobe para 0,95; com raio de dois pontos, a equivalência vai a 0,99. A diferença média é de cerca de um ponto de AUC, bem na borda da faixa. A vantagem é da ordem de um ponto, e a relevância prática depende da régua. *Âncora: cap. 4, seção 4.4; cap. 3, seção 3.7; os valores para 0,005 e 0,02 são recálculo, não estão na dissertação.*
- **(A42)** O que é o d de Cohen aqui? **R:** É a diferença média de AUC entre os dois modelos dividida pelo desvio padrão das diferenças entre datasets. Um d de 0,68 diz que a vantagem média vale cerca de dois terços da variação dela de dataset para dataset. *Âncora: cap. 3, seção 3.7; cap. 4, seção 4.4.*
- **(apoio)** Um d de 0,68 é grande? **R:** Seria moderado pela convenção de Cohen, que é contexto da literatura; a dissertação não classifica o 0,68. Para comparar: o TabPFN tinha 0,28 contra o XGBoost no núcleo de 11. *Âncora: cap. 4, seção 4.4.*
### [Cuidado]
- Não cite o 0,67 sem dizer "com faixa de um ponto de AUC".

## c6 · c6-comp · L1 · P
### [Tela]
Animação da análise por instância em três datasets (magictelescope, higgs, telco): as linhas em que os modelos concordam e a franja em que discordam.
### [Fala]
Agora olho linha por linha do conjunto de teste, comparando cada foundation model com o XGBoost. Nestes três datasets, os modelos concordam em 88 a 92% das linhas. A disputa acontece só na franja que resta, onde discordam. Ali, magictelescope e higgs pendem para o TabFM, e telco para o XGBoost. A vantagem é real, mas mora numa parte pequena dos dados.
### [Se perguntarem]
- **(A43)** O que é a franja? **R:** São as linhas em que o XGBoost e o foundation model dão respostas diferentes. Conforme o dataset, de 0,6% a 15,5% das instâncias. Em todo o resto os dois dizem a mesma coisa. *Âncora: cap. 4, seção 4.5.*
- **(N28)** Por que comparar só com o XGBoost, se no amazon_employee o melhor é o CatBoost? **R:** Porque a análise nasceu de uma pergunta específica: o que o XGBoost já aprende e o que o Transformer acrescenta. O desenho foi registrado com o XGBoost como referência antes de rodar, e não mudei depois. A consequência é um limite: o que eu digo sobre a franja vale contra o XGBoost; contra o CatBoost a análise não foi feita. *Âncora: cap. 4, seção 4.5; documento de desenho `docs/desenho-analise-complementaridade.md`.*

## c6 · c6-comp · L2 · R
### [Tela]
Mesma animação da parada anterior, em passo seguinte.
### [Fala]
Continuo na mesma animação. Repare que a franja muda de tamanho de dataset para dataset, e que o lado para o qual ela pende também muda. Não existe um padrão único.

## c6 · c6-comp · L3 · R
### [Tela]
Mesma animação da parada anterior, no passo final.
### [Fala]
Fechando a animação: o telco é o caso em que a franja pende para o XGBoost. Eu volto a ele daqui a pouco, porque ali a métrica escolhida muda o vencedor.

## c6 · c6-mcnemar · L1 · R
### [Tela]
"Por instância: uma franja pequena, com vitórias locais grandes e derrotas reais". Saldo do TabFM na franja por mil: jannis +59,6, magictelescope +43,3, phoneme +37,9, covertype +33,7, higgs +26,0, telco −29,8. Concordância mediana com o XGBoost 0,950 (TabPFN) e 0,936 (TabFM); franja de 0,6 a 15,5%; McNemar rejeita a 1% em 14 de 24 pares; saldo mediano +6,6 por mil (TabFM) e +2,8 (TabPFN); amazon_employee +266 por mil na classe minoritária; regressão: erro do FM menor em mais da metade das linhas em 9 de 10 pares. [cap. 4, seção 4.5]
### [Fala]
Os números completos. O saldo por mil é quantos acertos líquidos o foundation model ganha a cada mil linhas: mais 59,6 em jannis, menos 29,8 em telco. O teste de McNemar olha só as linhas em que exatamente um dos dois acerta e pergunta se a divisão poderia ser meio a meio. Ele rejeita a 1% em catorze dos vinte e quatro pares. O saldo mediano do TabFM é de mais 6,6 por mil: positivo, pequeno.
### [Se perguntarem]
- **(A43)** Quais são os 24 pares? **R:** Doze datasets de classificação vezes dois foundation models, cada um contra o XGBoost. *Âncora: cap. 4, seção 4.5.*
- **(N27)** Houve correção para comparações múltiplas nos 24 testes? **R:** A dissertação não aplica correção; usa um corte de 1% por par. Fiz a conta mais conservadora, Bonferroni, dividindo 1% por 24: onze dos catorze continuam rejeitando. Saem os dois pares de amazon_employee e o do telco com o TabFM. Com vinte mil linhas por hold-out o McNemar detecta diferenças pequenas, por isso eu olho o saldo por mil junto do p. *Âncora: cap. 4, seção 4.5; a correção é recálculo, não está na dissertação.*

## c6 · c6-compfig · L1 · R
### [Tela]
A figura da dissertação: o saldo por mil, dataset a dataset, e o ganho por quintil de margem do XGBoost · a concentração aparente no quintil incerto não passou no teste registrado (H-C2 refutada pelo critério registrado). [cap. 4, seção 4.5 · 8.1]
### [Fala]
A mesma franja na figura da dissertação. À esquerda, o saldo por mil, com sinal variando por dataset. À direita, o ganho separado por quintis da margem do XGBoost, isto é, do quão seguro ele estava. Parece que o ganho se concentra onde o XGBoost está inseguro, mas essa hipótese foi registrada antes com um critério, e foi refutada por ele.

## c6 · c6-telco · L1 · R
### [Tela]
"telco: a métrica escolhida inverte o vencedor": acurácia 0,771 (TabFM) contra 0,801 (XGBoost); recall da classe minoritária 0,663 contra 0,570; acurácia balanceada 0,737 contra 0,727. Em acurácia balanceada, o TabFM é o melhor dos três em 9 das 10 binárias · limiar de 0,5 não otimizado. [cap. 4, seção 4.5]
### [Fala]
O telco mostra que a métrica pode inverter o veredito. No limiar de 0,5, o TabFM perde em acurácia, 0,771 contra 0,801, e perde a franja. Mas ele encontra mais clientes que vão cancelar: recall de 0,663 contra 0,570. Se perder um cliente custa mais que um alarme falso, a aplicação paga o recall. Quem decide a métrica é quem usa o modelo; eu reporto as duas.
### [Se perguntarem]
- **(A45)** O que é o problema da coluna TotalCharges? **R:** A coluna chega do OpenML como texto e vira uma categórica com 6.531 níveis, quase um por cliente; no conjunto de teste quase tudo cai em categoria desconhecida. O tratamento é igual para os catorze, mas só o TabFM sofre: com a coluna numérica, a AUC dele vai de 0,8233 para 0,8515, do último lugar para o primeiro. A dissertação declara isso como limitação. *Âncora: cap. 3, seção 3.9; cap. 4, seção 4.5.*
### [Cuidado]
- Não diga "o TabFM perdeu no telco" sem a ressalva do pré-processamento e da métrica.

## c6 · c6-mec · L1 · R
### [Tela]
"As hipóteses de mecanismo, em sua maioria, foram refutadas." H-C1 alta concordância: confirmada (0,950 e 0,936) · H-C2, H-C3, H-C4: refutadas pelos critérios registrados · os dados não mostram a vantagem encolhendo com o tamanho, e não mostram crescendo.
### [Fala]
Por que o foundation model ganha? Antes de rodar a análise, registrei quatro hipóteses com critério. A primeira, alta concordância, se confirmou. As outras três eram explicações: o ganho se concentraria onde o XGBoost está inseguro, viria da classe minoritária, encolheria com tabelas grandes. As três foram refutadas pelos critérios registrados. Eu sei onde ele ganha e onde perde; não tenho uma explicação testada do porquê.
### [Se perguntarem]
- **(A44)** O que significa "refutada" aqui? **R:** Que o critério registrado foi aplicado e a hipótese não o cumpriu: sem maioria significativa na H-C2 e na H-C3, ρ ≥ 0 na H-C4. Não quer dizer "provou-se o contrário": nenhum teste rejeita na direção oposta. Os dados não mostram a vantagem encolhendo com o tamanho, nem crescendo. Eu reporto esse negativo com o mesmo destaque dos positivos. *Âncora: cap. 4, seção 4.5.*

## c6 · c6-lim2 · L1 · P
### [Tela]
"Um viés indutivo que serve a alguns datasets, não uma capacidade universal." Mais de 10 classes: nenhum dos dois roda · licenças não comerciais · relatório do TabFM sem revisão por pares.
### [Fala]
O que fica desta cena: o TabFM traz um viés indutivo que serve a alguns datasets, não uma capacidade universal. Viés indutivo é o conjunto de suposições que o modelo traz para prever o que não viu; quando combinam com os dados, ajudam, quando não combinam, atrapalham. E há limites práticos: mais de dez classes, licença não comercial, relatório sem revisão por pares. A próxima pergunta é quanto ele custa.
### [Se perguntarem]
- **(A46)** O que é viés indutivo, com um exemplo do trabalho? **R:** Nenhum modelo aprende só com os dados; para prever uma linha nova, ele precisa de alguma suposição. A árvore supõe que cortes numa coluna de cada vez resolvem; o foundation model traz as suposições do pré-treino. No meu benchmark o TabFM ganha a franja com folga em jannis e covertype e perde em telco. A definição é contexto da literatura, de Mitchell (1980). *Âncora: cap. 4, seção 4.5; contexto: Mitchell (1980).*
### [Cuidado]
- Não diga "o TabFM é o melhor modelo tabular". Diga "lidera neste benchmark, com estes limites".

---

# Cena 7: O preço

> Tempo do caminho principal: 2,5 min · 5 paradas principais · 6 de reserva
> Ideia da cena em uma frase: o líder de acerto é o modelo mais caro de servir, cerca de cinco ordens de grandeza acima do XGBoost no dataset de referência, e esse fator só vale com o nome do dataset e no regime de lote.
> De onde venho e para onde vou: venho da cena 6, em que o TabFM assumiu a liderança de acerto sem separação estatística; daqui saem dois caminhos, decidir com a latência na conta (cena 8) ou recuperar parte do ganho num modelo barato (cena 9).

## c7 · c7-cap · L1 · P
### [Tela]
Cartela da cena: "CENA 7 · O preço · Quanto custa servir cada previsão?". Não há números na tela.
### [Fala]
Até aqui falei só de acerto. Agora, de preço. Medi três custos em tempo de relógio, na mesma máquina: o treino; o ajuste, que é a busca das melhores configurações; e a latência, o tempo para prever uma linha nova. Nos dois primeiros, os foundation models vão muito bem. O terceiro muda a história, e começo definindo como foi medido.
### [Se perguntarem]
- **(A51)** O senhor mediu energia ou custo em dinheiro? **R:** Não medi. Os três custos da dissertação são tempos de relógio, na mesma máquina: treino, ajuste e latência. Tempo de máquina é um indicador de custo, não o custo: uma GPU ocupada e uma CPU ocupada não custam o mesmo por segundo. A dissertação lista esse ponto entre as limitações: o custo é medido só em tempo, sem energia nem dinheiro. A minha leitura, sem número, é que em dinheiro os dois fatores pioram para o foundation model: mais tempo, e GPU no lugar de CPU. *Âncora: cap. 3, seção 3.8; cap. 2, seção 2.1; cap. 4, seção 4.2.*
### [Cuidado]
- Não diga "custo" como se fosse dinheiro ou energia. Diga "custo em tempo de relógio, numa máquina declarada".

## c7 · c7-pistas · L1 · R
### [Tela]
Duas pistas lado a lado. Em cima: "linha → árvore → ŷ". Embaixo: "linha + a tabela inteira → Transformer → ŷ", com o contador "ensemble: membro 1 de 8".
### [Fala]
Esta tela mostra por que o preço é diferente. Um modelo comum, depois de treinado, guarda o que aprendeu nos pesos e recebe só a linha nova. O foundation model não guarda nada da minha tabela. Ele recebe a tabela de treino inteira, que eu chamo de contexto, junto com a linha a prever, e reprocessa esse contexto a cada passagem. E repete isso 8 vezes, uma por membro do ensemble, que é o comitê de previsões cuja média vira a resposta. Quanto maior a tabela, mais trabalho. Volto agora aos custos medidos.
### [Se perguntarem]
- **(A49)** Por que a latência do foundation model cresce com o contexto? **R:** Porque o conjunto de treino viaja com o modelo em toda previsão: cada passagem reprocessa o contexto inteiro, e o ensemble multiplica esse custo. Eu medi isso em três tamanhos, na mesma máquina: o TabPFN custa 840 microssegundos por linha no credit_g, que tem mil amostras, 7.416 no adult e 45.578 no cardiovascular, que tem 70 mil. No cardiovascular, o treino passa de 50 mil linhas e o TabPFN tira a média de 4 subamostras de 8 membros, e a dissertação registra isso junto do 45.578. Ela não dá uma fórmula de complexidade, e eu não afirmo uma; quanto da subida vem das subamostras não foi decomposto. *Âncora: cap. 2, seção 2.2; cap. 3, seções 3.3 e 3.9; cap. 4, seção 4.2.*
- **(N22)** São 8 passagens por previsão, sempre? **R:** São 8 membros por modelo. Acima de 50 mil linhas de treino, o TabPFN usa 4 subamostras de 50 mil, cada uma com 8 membros. A medição de referência não é afetada: o adult fica abaixo desse teto e roda com um modelo só. A dissertação registra isso: 32 passagens em 6 datasets, e no cardiovascular_disease só no ajuste final. *Âncora: cap. 3, seção 3.3; código do wrapper do TabPFN no repositório.*
### [Cuidado]
- Não diga "a atenção é quadrática no contexto" como resultado meu. Diga "cada passagem reprocessa o contexto inteiro; a dissertação não afirma a ordem de complexidade".
- Não diga "roda sempre 8 vezes". Diga "8 membros por modelo; acima de 50 mil linhas de treino, 4 subamostras de 50 mil, cada uma com 8 membros".

## c7 · c7-custos · L1 · R
### [Tela]
Tabela "Três custos, três histórias". Treino: GBDT cerca de 0,7 s (LightGBM, XGBoost); deep learning até cerca de 200 s (SAINT, STab); foundation models, TabFM 0,18 s e TabPFN 1,35 s. Ajuste: GBDT 104 s (LightGBM); deep learning até 14.622 s (STab); foundation models, zero. Rodapé: o terceiro custo, a latência de predição, é o que muda a história.
### [Fala]
Nos dois primeiros custos, os foundation models vencem com folga. Treinar o modelo final leva cerca de 0,7 segundo num boosting e até cerca de 200 segundos nas redes com atenção. Para o foundation model, "treinar" é só montar o contexto: 0,18 segundo no TabFM e 1,35 no TabPFN. O ajuste de hiperparâmetros vai de 104 segundos no LightGBM a 14.622 no STab, e é zero nos foundation models, que eu uso sem busca. Se a história parasse aqui, eles seriam os mais baratos. O terceiro custo inverte esse quadro.
### [Se perguntarem]
- **(N30)** O que é "treino" de 0,18 segundo num modelo que não treina? E por que o custo de ajuste é reportado sem o adult? **R:** Para um foundation model usado sem ajuste, treinar é só carregar a tabela de treino como contexto; nenhum peso muda. O número não inclui o pré-treino, que a dissertação não mede como custo. O ajuste é mediana entre datasets sem o adult porque, no adult, sete redes da primeira leva receberam 100 tentativas em vez de 25, e incluí-lo misturaria orçamentos diferentes. *Âncora: cap. 2, seção 2.2; cap. 4, seção 4.2; cap. 3, seções 3.4 e 3.9; Apêndice A (tabela de custos).*
- **(A51)** Esses custos viram dinheiro ou energia? **R:** Não. São tempos de relógio numa máquina. Energia e custo em dinheiro não foram medidos, e a dissertação não discute o ponto. *Âncora: cap. 3, seção 3.8; não discutido na dissertação.*

## c7 · c7-escada · L1 · P
### [Tela]
Gráfico de barras que vai se formando, com o título "µs por linha, hold-out de adult". A legenda diz: lote amortizado, cada modelo no seu dispositivo natural, GBDT em CPU, redes e foundation models em GPU.
### [Fala]
Latência de serviço é o tempo para prever uma linha, em microssegundos, milionésimos de segundo. Cada modelo prevê de uma vez o hold-out inteiro do adult, e divido o tempo pelo número de linhas. É custo amortizado em lote, não o tempo de resposta de uma requisição. Cada modelo roda onde seria servido: árvores em CPU, redes e foundation models em GPU. Agora, os dois extremos.
### [Se perguntarem]
- **(A47)** Comparar um GBDT em CPU com um foundation model em GPU é justo? Que máquina foi usada? **R:** A pergunta que eu quis responder é quanto custa servir cada modelo do jeito que ele seria servido. O protocolo é o mesmo para os 14: mediana de 5 passagens sobre o hold-out do adult, depois de um aquecimento. Tudo numa máquina só, com uma GPU RTX 5080 de 16 GB e 32 GB de RAM. Não é uma comparação de hardware igual, é de regime de serviço, e a GPU favorece o foundation model; mesmo assim ele fica cinco ordens de grandeza acima. A máquina é declarada: uma RTX 5080 de 16 GB e uma CPU AMD Ryzen 7 9800X3D, de 8 núcleos e 16 threads, em que os GBDTs usam todas as threads. A sensibilidade a outro hardware não foi medida, limitação declarada. *Âncora: cap. 3, seções 3.8 e 3.9; cap. 4, seção 4.2.*
- **(A48)** Por que medir em lote? O que mudaria linha a linha? **R:** Medi em lote porque é o regime em que consigo aplicar exatamente o mesmo procedimento aos 14 modelos. Num serviço com uma requisição por vez entram custos fixos por chamada que o lote dilui. A dissertação diz que o serviço linha a linha deve estreitar as diferenças, e diz também que isso não foi medido. O que eu afirmo vale para lote amortizado, numa máquina declarada. *Âncora: cap. 3, seções 3.8 e 3.9; cap. 4, seção 4.2.*
### [Cuidado]
- Não diga "no mesmo hardware". Diga "na mesma máquina, cada modelo no seu dispositivo natural".

## c7 · c7-escada · L2 · R
### [Tela]
O mesmo gráfico, agora com as barras dos 14 modelos em quatro degraus. Para caber o último degrau, o dos foundation models, a escala recua.
### [Fala]
Os 14 modelos formam quatro degraus. No mais rápido está o XGBoost, com 0,33 microssegundo por linha. Logo acima vêm os outros boostings, as redes do tipo MLP e as duas KANs, entre 1,4 e 3,5. As redes com atenção custam dezenas de microssegundos: TabNet 17, FT-Transformer 29, SAINT 45. E no último degrau ficam TabPFN, com 7.416, STab, com 8.645, e TabFM, com 43.262. Rede neural, portanto, não é sinônimo de serviço caro: quem decide é a arquitetura. Para o último degrau caber na tela, a escala precisa recuar.
### [Se perguntarem]
- **(N31)** Essa escada vale em outros datasets? **R:** A ordem vale nas pontas. Repeti o protocolo em dois controles, o credit_g e o cardiovascular, e a concordância entre as ordenações, medida pelo coeficiente de Spearman, ficou entre 0,78 e 0,95. O XGBoost é o mais rápido nos três e o TabFM o mais lento nos três. O meio embaralha, principalmente no dataset pequeno. *Âncora: cap. 3, seção 3.9; ordens por dataset recalculadas dos artefatos de latência.*

## c7 · c7-escada · L3 · R
### [Fala]
Mesma tela; sigo.

## c7 · c7-chave · L1 · P
### [Tela]
Dois números grandes: "0,33 ⟷ 43.262". Abaixo: "cerca de cinco ordens de grandeza · 131.097 vezes em adult".
### [Fala]
O XGBoost, um comitê de árvores, prevê uma linha em 0,33 microssegundo. O TabFM, o líder de acerto, leva 43.262. São cerca de cinco ordens de grandeza, e cada ordem é uma multiplicação por dez. A causa é estrutural: a árvore recebe só a linha nova, e o foundation model reprocessa a tabela de treino inteira a cada previsão. Mas esse fator é do adult, e tem limite.
### [Se perguntarem]
- **(A48)** Então o TabFM demora 43 milissegundos para responder? **R:** Não é isso que o número diz. 43.262 microssegundos é o custo médio por linha dentro de um lote de 9.769 linhas, que levou cerca de 423 segundos no total. Não é o tempo de resposta de uma requisição isolada, que eu não medi. *Âncora: cap. 3, seção 3.8; cap. 4, seção 4.2; total do lote: artefato de latência do adult.*
- **(A49)** E o TabPFN, o outro foundation model? **R:** No adult ele custa 7.416 microssegundos por linha, 22.473 vezes o XGBoost. São quatro a cinco ordens de grandeza para os dois foundation models, pelo mesmo motivo: o contexto viaja em toda previsão. *Âncora: cap. 4, seção 4.2.*
- **(apoio)** Qual é a razão exata no adult? **R:** 131.097 vezes, de 0,33 para 43.262 microssegundos por linha, em lote. É esse o número que se arredonda para cerca de cinco ordens de grandeza. *Âncora: cap. 4, seção 4.2.*
### [Cuidado]
- Não diga "o TabFM responde em 43 milissegundos". Diga "custa cerca de 43 mil microssegundos por linha, em lote".
- Não diga "cem mil vezes mais lento" sem o dataset. Diga "131.097 vezes no adult".

## c7 · c7-lim · L1 · P
### [Tela]
"Nenhum fator vale sem o dataset: de 3.079 a 247.402 vezes (três datasets medidos)." Abaixo: medido em lote; serviço linha a linha não foi medido · TabFM com contexto completo: cerca de 394 ms por linha em year_prediction (medição da fronteira, cena 9). A legenda cita a ordem estável entre os 14 (Spearman 0,78 a 0,95).
### [Fala]
Nenhum fator vale sem o nome do dataset. Medi a latência em três. No pequeno, o credit_g, a razão entre TabFM e XGBoost é de 3.079 vezes; no maior, o cardiovascular, 247.402. Quanto maior a tabela de contexto, mais caro o foundation model. A ordem entre os 14 é estável, os valores não. E é lote: linha a linha e outro hardware não foram medidos. A ordem de grandeza muda a pergunta.
### [Se perguntarem]
- **(N32)** Essa faixa "entre datasets" vem de quantos datasets? **R:** De três. A medição completa dos 14 modelos foi feita no adult, e repeti o mesmo protocolo em dois controles: o credit_g, com mil amostras, e o cardiovascular, com 70 mil. A faixa de 3.079 a 247.402 é a desses três pontos, não de 18 datasets. Ela serve para mostrar que o fator depende do tamanho da tabela. *Âncora: cap. 3, seções 3.8 e 3.9; cap. 4, seção 4.2.*
- **(N31)** O que significa Spearman de 0,78 a 0,95? **R:** O coeficiente de Spearman mede se duas ordenações concordam: 1 é a mesma ordem, 0 é nenhuma relação. Entre o adult e o cardiovascular deu 0,95; com o credit_g, que é pequeno, 0,78 e 0,80. As pontas não mudam: XGBoost sempre o mais rápido, TabFM sempre o mais lento. O que embaralha é o meio. *Âncora: cap. 3, seção 3.9; os três coeficientes foram recalculados dos artefatos.*
- **(A49)** De onde vêm os 394 milissegundos por linha? **R:** São do TabFM no year_prediction, com contexto completo de 50 mil linhas, na medição da fronteira do capítulo de destilação. É outra medição: passagem única cronometrada, não a mediana de 5. É o caso extremo que eu medi. Por que esse dataset é o extremo, a dissertação liga ao tamanho do contexto; o papel das 90 colunas é leitura minha. *Âncora: cap. 4, seção 4.4; cap. 6 (medição da fronteira).*
- **(A48)** E no serviço linha a linha? **R:** Não medi. A dissertação registra a expectativa de que as diferenças se estreitem, porque os custos fixos por chamada pesam mais nos modelos rápidos, mas é expectativa, não resultado. *Âncora: cap. 4, seção 4.2; cap. 3, seção 3.9.*
### [Cuidado]
- Não diga "a razão varia de 3 mil a 247 mil entre os 18 datasets". Diga "em três datasets medidos".
- Não junte 394 ms e 43.262 µs como se fossem da mesma medição. Diga "os 394 ms vêm da medição da fronteira, em passagem única".

## c7 · c7-figlat · L1 · R
### [Tela]
A figura da dissertação: a mesma escada, medida, em microssegundos por linha, por família, no hold-out de adult, em escala logarítmica.
### [Fala]
Esta é a figura como está na dissertação. São as mesmas barras da animação, agora coloridas por família e em escala logarítmica, em que cada passo do eixo é uma multiplicação por dez. Quanto mais baixa a barra, mais rápido o modelo. Os quatro degraus aparecem de novo: o XGBoost sozinho embaixo, o grupo rápido logo acima, as redes com atenção no meio e, no alto, TabPFN, STab e TabFM. A figura não acrescenta número novo. Ela mostra que a animação não exagerou a distância. Passo ao que essa distância faz com as escolhas defensáveis.

## c7 · c7-pareto · L1 · R
### [Tela]
Texto das fronteiras. Núcleo de 11: fronteira de treino TabPFN, XGBoost, LightGBM; de latência, XGBoost e TabPFN. Grade de 14: o TabFM sozinho no treino; latência XGBoost, TabPFN, TabFM. Todo o deep learning clássico é dominado nos dois planos. Até cerca de 300 vezes de diferença de treino entre os modelos de fato treinados.
### [Fala]
Com dois critérios, acerto e custo, nem sempre existe um melhor. Um modelo domina outro quando é pelo menos tão bom nos dois e melhor em um. A fronteira de Pareto é o conjunto dos modelos que nenhum outro domina: são as escolhas defensáveis. Num exemplo inventado, A tem posição 3 e custa 1 segundo, B tem posição 5 e custa 10: B está dominado. No núcleo de 11, a fronteira contra o treino é LightGBM, XGBoost e TabPFN, e contra a latência é XGBoost e TabPFN. Nos dois planos, o deep learning clássico fica dominado. Daí a pergunta que fecha a cena.
### [Se perguntarem]
- **(A50)** Por que a composição da fronteira muda com o resumo de acurácia? **R:** Porque a fronteira é sensível à ordem no eixo de acerto. Com a AUC média no lugar do rank médio, o CatBoost entra na fronteira de treino e toma o lugar do TabPFN na de latência. A dissertação declara essa dependência. A minha leitura do motivo é que o rank conta posições e a média soma magnitudes. A afirmação que sobrevive às duas versões é que o deep learning clássico fica dominado. *Âncora: cap. 2, seção 2.6; cap. 4, seção 4.2.*
- **(N33)** O eixo de acurácia é o rank de quê? E o de custo? **R:** O de acurácia é o rank médio nas dez tarefas de classificação binária, não nas 18. O de custo é, num painel, o tempo mediano de treino sobre os 18 datasets, 17 para os foundation models, e no outro a latência medida no adult. Então a fronteira que eu mostro é uma afirmação sobre classificação binária. *Âncora: cap. 4, seção 4.2 (legenda da figura das fronteiras).*
- **(A50)** De onde vêm as "300 vezes"? **R:** É a razão entre o maior e o menor tempo mediano de treino entre os modelos de fato treinados: cerca de 200 segundos nas redes com atenção contra cerca de 0,7 nos boostings mais rápidos. *Âncora: cap. 4, seção 4.2.*
### [Cuidado]
- Não diga "quem está na fronteira é o melhor". Diga "quem está na fronteira não é dominado naquele par de eixos, com aquele resumo".
- Não diga "entre modelos equivalentes". Diga "entre os modelos de fato treinados".

## c7 · c7-ponte · L1 · P
### [Tela]
"A pergunta muda: a latência cabe no caso de uso?" Dois caminhos: como decidir → cena 8; como recuperar → cena 9. Rodapé: o que fica desta cena, cinco ordens de grandeza, e dois caminhos.
### [Fala]
A pergunta deixa de ser qual família vence. Passa a ser: a latência do foundation model cabe no meu caso de uso? Em lote, sem pressa, talvez caiba. Em microssegundos por linha, não. Daí saem dois caminhos: decidir com a latência na conta, ou recuperar parte do ganho num modelo barato de servir, a destilação. Começo pela decisão.
### [Se perguntarem]
- **(A51)** Além da latência, o custo em dinheiro ou em energia entra nessa decisão? **R:** Na dissertação, não: nenhum dos dois foi medido, e o arcabouço da próxima cena pesa só acurácia e latência. Estender a análise a mais critérios está no trabalho futuro. *Âncora: cap. 5, seção 5.6; cap. 7 (trabalho futuro); energia e dinheiro: não discutido na dissertação.*
### [Cuidado]
- Não diga "o foundation model é inviável em produção". Diga "a latência dele cabe ou não cabe conforme o caso de uso; no regime de microssegundos por linha, a forma nativa fica fora".

---

# Cena 8: Decidir

> Tempo do caminho principal: 5,0 min · 10 paradas principais · 15 de reserva
> Ideia da cena em uma frase: tentar aprender a escolher o modelo falha com 18 datasets; o que resta são políticas fixas comparadas de forma descritiva pelo regret, uma virada medida quando a latência entra na conta e um fluxograma de restrições que é síntese, não política avaliada.
> De onde venho e para onde vou: venho da cena 7, que mostrou o preço de servir o líder de acerto; saio para a cena 9, que mede um caminho para contornar esse preço, a destilação.

## c8 · c8-cap · L1 · P
### [Tela]
Cartela da cena: "CENA 8 · Decidir · Qual política de escolha de modelo sobrevive à avaliação?". Não há números na tela.
### [Fala]
Agora fecho a contribuição 3. Dá para escolher o modelo antes de treinar? Quatro passos. Primeiro, tentei aprender a escolher: um classificador pequeno, o roteador, olha o dataset e prevê a família vencedora. Segundo, por que falhou. Terceiro, o que restou: regras fixas, comparadas por uma medida de perda. Quarto, a latência. Começo pela régua.
### [Se perguntarem]
- **(G28)** A contribuição 3 é um sistema que recebe o meu problema, por exemplo precificar produtos num supermercado, e devolve um modelo com justificativa? **R:** Não, e essa é justamente a parte negativa da contribuição. Eu tentei construir esse recomendador automático: um modelo que olha características do dataset e prevê a família vencedora. Ele falhou quando testado em datasets que não viu. O que a dissertação entrega no lugar é um fluxograma de perguntas que a pessoa responde antes de treinar, e esse fluxograma é uma síntese dos estudos, não uma política que eu avaliei. Não existe software que receba a descrição do problema e devolva um modelo. *Âncora: cap. 1, seção 1.4; cap. 5, seções 5.2 e 5.5.*
- **(G29)** Não entendi roteador negativo, regret e latência. Pode construir do zero? **R:** São quatro passos. Um: cada dataset vira uma linha de uma tabelinha, e um classificador tenta prever a família que ganhou ali. Dois: testado em datasets que não viu, ele acerta menos que chutar sempre a família mais comum, porque só tem 17 exemplos por rodada. Três: sobram regras fixas, comparadas pelo regret, que é quanto se perde em relação ao melhor modelo de cada dataset. Quatro: quando a latência entra na nota com 10 a 20% do peso, o foundation model deixa de ser a melhor regra. *Âncora: cap. 5, seções 5.2, 5.3 e 5.4.*
### [Cuidado]
- Não diga "roteador que recomenda" nem "o framework recomenda um modelo". Diga "tentei aprender a escolher, falhou, e ficou um fluxograma de restrições".

## c8 · c8-def · L1 · P
### [Tela]
"A régua: regret normalizado", com a fórmula regret(F) = |m* − m_F| / |m* − m⁻|. Legenda dos símbolos: m* é o melhor da grade, m⁻ o pior, m_F o melhor da família recomendada; 0 = a família contém o melhor; 1 = o melhor dela é o pior.
### [Fala]
A régua é o regret, arrependimento: quanto perco por seguir uma recomendação em vez de usar o melhor modelo daquele dataset. Divido essa perda pela distância entre o melhor e o pior modelo, porque cada tarefa tem a sua métrica. Fica entre 0 e 1. Zero: a família recomendada contém o melhor. Um: o melhor dela é o pior de todos. No adult: foundation models, 0; boosting, 0,10; redes, 0,60. Ela mede um teto: credita o melhor da família.
### [Se perguntarem]
- **(A52)** Por que regret normalizado e não a diferença bruta de métrica? **R:** Porque os datasets têm métricas em escalas diferentes: AUC na binária, log-loss na multiclasse, RMSE na regressão. Essas diferenças não se somam. Dividindo pela distância entre o melhor e o pior modelo do dataset, tudo fica entre 0 e 1 e dá para agregar. O preço é que a régua depende de quem é o pior modelo, e a dissertação não traz uma análise de sensibilidade a esse ponto. *Âncora: cap. 5, seção 5.1; cap. 2, seção 2.6.*
- **(A52)** Por que os estudos de 11 e de 14 modelos não se comparam linha a linha? **R:** Porque a normalização depende do melhor e do pior de cada estudo. Quando entram três modelos novos, a régua muda. No adult, sempre boosting tem regret 0,000 com 11 modelos e 0,10 com 14: nada mudou no boosting, mudou quem é o melhor. Por isso comparo políticas dentro de cada estudo. O zero no estudo de 11 foi recalculado dos artefatos. *Âncora: cap. 5, seção 5.1.*
- **(N39)** A régua credita o melhor da família. E se eu usar só o XGBoost, sempre? **R:** A dissertação não traz essa linha; a tabela tem as famílias e os dois foundation models. Recalculei dos artefatos: na grade de 14, sempre XGBoost tem regret médio 0,350, mediano 0,344 e pior caso 0,705. É um pouco pior que o teto da família, que é 0,305 e 0,291. Digo sempre que é uma conta minha, fora do texto. *Âncora: recálculo sobre os resultados agregados do repositório; teto da família em cap. 5, seção 5.3.*
- **(apoio)** Pode dar um exemplo da régua num dataset real? **R:** No adult, o melhor dos 14 é um foundation model, então recomendar essa família dá regret 0; recomendar boosting dá 0,10; recomendar redes, 0,60. Cada valor é o do melhor modelo da família, e por isso a régua mede o teto da família recomendada. *Âncora: cap. 5, seção 5.1.*
### [Cuidado]
- Não diga "regret de 10% de AUC". Diga "0,10 da distância entre o melhor e o pior modelo daquele dataset".
- Não diga "o regret do XGBoost" ao ler as linhas de família. Diga "o regret do teto da família".

## c8 · c8-regret · L1 · R
### [Tela]
Uma régua horizontal de "melhor · regret 0" a "pior · regret 1", com três marcas no adult: FM 0, GBDT 0,10, DL 0,60. Rodapé: mede o teto da família recomendada.
### [Fala]
Aqui a régua aparece num dataset real, o adult. O melhor modelo dos 14 ali é um foundation model, então recomendar essa família tem regret zero. Recomendar boosting custa 0,10: o melhor boosting fica a um décimo do caminho entre o melhor e o pior modelo. Recomendar redes custa 0,60, mais da metade do caminho. Repare que cada marca é o melhor modelo da família, não um modelo específico. Por isso eu digo que a régua mede o teto da família recomendada. Com a régua entendida, passo ao teste do roteador.
### [Se perguntarem]
- **(A52)** Regret 0,10 quer dizer 10% pior em AUC? **R:** Não. Quer dizer 10% da distância entre o melhor e o pior modelo daquele dataset. Se o pior for um modelo muito ruim, a régua estica e todos os regrets encolhem. É uma posição relativa dentro do dataset, não uma magnitude na métrica. *Âncora: cap. 5, seção 5.1.*

## c8 · c8-lodo · L1 · P
### [Tela]
Animação com 18 datasets: "17 ensinam, 1 é previsto; repete 18 vezes (LODO)".
### [Fala]
Para aprender a escolher, cada dataset vira uma linha de uma tabelinha. As colunas são meta-características, medidas antes de treinar: tamanho, número de atributos, desbalanceamento, fração de categóricas. O rótulo é a família que venceu ali. O roteador é uma árvore de decisão pequena treinada nessa tabela. O teste é o LODO, deixar um de fora: 17 ensinam, um é previsto, e repito 18 vezes.
### [Se perguntarem]
- **(A53)** Quais meta-características o roteador usou? **R:** Quatro propriedades do dataset: número de linhas, número de atributos, razão de desbalanceamento e fração de atributos categóricos. A árvore recebe sete entradas: as duas contagens em logaritmo de base 10, o desbalanceamento, a fração de categóricas e três indicadores do tipo de tarefa. A dissertação declara as sete. O rótulo a prever é a família do modelo com a melhor métrica primária no hold-out. *Âncora: cap. 5, seção 5.2; cap. 2, seção 2.6.*
- **(N34)** O tamanho que o roteador vê é o usado no experimento ou o original? **R:** É o tamanho original no OpenML. O benchmark limita cada dataset a 100 mil amostras, mas a meta-característica foi calculada sobre a tabela inteira; em três datasets isso faz diferença. A dissertação declara isso, e eu não refiz a análise com o tamanho limitado. A minha expectativa é que não mude o resultado, que é negativo de qualquer modo, mas é expectativa. *Âncora: cap. 5, seção 5.2.*
- **(N35)** O helena, onde os foundation models não rodam, entra nessa avaliação? **R:** Entra na taxa de acerto, que é sobre os 18 datasets, e sai do regret da árvore, que agrega 17. Nos dois estudos a árvore indicou foundation model para o helena, que tem 100 classes: uma indicação que nem dá para executar, e que conta como erro. A dissertação declara as duas coisas: os 17 do regret e o erro no helena contado na taxa de acerto. *Âncora: cap. 5, seções 5.2 e 5.3; artefatos de validação LODO.*
### [Cuidado]
- Não diga "validei o roteador". Diga "testei o roteador fora da amostra, deixando um dataset de fora por vez".

## c8 · c8-neg · L1 · P
### [Tela]
"O roteador aprendido perde para o chute da maioria." Abaixo: taxa de acerto 0,11 contra 0,44 (11 modelos) · 0,72 contra 0,78 (14) · maioria = família que mais vence: FM em 8 de 18 e em 14 de 18 · resultado negativo.
### [Fala]
O roteador perde para o palpite mais preguiçoso: responder sempre a família que mais vence. Com 11 modelos, acerta 0,11 contra 0,44 do palpite. Com 14, 0,72 contra 0,78, e só porque passou a responder foundation model em quase tudo. Por que falhou? Cada rodada tem só 17 exemplos, e o que se aprende é ruído. Não aprendível com este N, não impossível. Restam regras fixas.
### [Se perguntarem]
- **(A54)** Por que a linha de base da maioria é 0,44 no núcleo e 0,78 na grade de 14? **R:** Ela é a fração de datasets em que a família mais frequente de fato vence. No núcleo de 11, a família dos foundation models, que ali é só o TabPFN, vence em 8 dos 18, e 8 sobre 18 dá 0,44. Com o TabFM na grade, vence em 14 dos 18, e dá 0,78. A linha de base sobe porque o problema ficou mais fácil de chutar, não porque algum roteador melhorou. Uma ressalva: as duas taxas contam como erro a indicação de foundation model no helena, onde nenhum roda; sem o helena, na grade de 14, a árvore fica em 0,76 e a maioria em 0,82, e a árvore continua abaixo. As contagens 8 e 14 vêm dos artefatos; as taxas estão na dissertação. *Âncora: cap. 5, seção 5.2; artefatos de validação LODO.*
- **(G31)** Dê os dois números do roteador e o que eles significam. **R:** No núcleo de 11, a árvore acerta 2 de 18, que é 0,11, contra 0,44 de quem chuta a maioria. Na grade de 14, acerta 13 de 18, que é 0,72, contra 0,78. Nos dois casos fica abaixo do palpite trivial. A taxa de acerto é a fração dos 18 datasets em que a família prevista é a do modelo vencedor. *Âncora: cap. 5, seção 5.2.*
- **(N36)** Com três famílias, o acaso acerta um terço. Como o roteador acerta só 0,11? **R:** Porque ele não chuta, ele aprende a coisa errada. Com 11 modelos, as vitórias se dividiam em 8, 5 e 5. A cada rodada a árvore acha um padrão nos 17 datasets, mas o padrão é ruído, e no dataset que ficou de fora dá errado quase sempre. A dissertação atribui a falha ao tamanho da amostra, como causa mais provável. *Âncora: cap. 5, seção 5.2 (l. 168-170); contagens: artefatos.*
- **(N37)** Com 14 modelos o roteador acerta 72% e tem regret mediano zero. Então quase funciona? **R:** Não. Com 14 modelos a árvore aprendeu a dizer foundation model para quase tudo: prevê essa família em 17 dos 18 datasets. Como a família vence em 14, ela acerta bastante sem distinguir nada. Nos quatro datasets em que outra família vence, erra os quatro. O regret mediano zero é o mesmo da política fixa, porque ela virou a política fixa. *Âncora: cap. 5, seção 5.2; contagem 17 de 18: artefatos.*
### [Cuidado]
- Não diga "o roteador melhorou de 0,11 para 0,72". Diga "com 14 modelos a árvore passou a responder foundation model em quase tudo e ainda fica abaixo do palpite da maioria".
- Não diga "é impossível aprender a escolher". Diga "não aprendível sob LODO, com estas classes de roteador, neste N".

## c8 · c8-r-roteador · L1 · R · NOVA
### [Tela]
Título "O roteador, do zero". Três linhas: ideia, prever a família vencedora por tamanho, colunas, desbalanceamento e fração de categóricas; LODO, 17 datasets ensinam, 1 é previsto, cada rodada tem só 17 exemplos; linha de base, chutar sempre a família que mais vence. Mini-tabela: núcleo de 11, maioria 8 de 18 = 0,44, árvore 0,11; grade de 14, maioria 14 de 18 = 0,78, árvore 0,72.
### [Fala]
Refaço o caminho devagar. A ideia era prever a família vencedora a partir de quatro propriedades do dataset. O teste foi deixar um dataset de fora por vez, de modo que cada rodada treina com 17 exemplos. A comparação é com o palpite que não olha nada: responder sempre a família que mais vence. No núcleo, esse palpite acerta 8 de 18, e a árvore fica em 0,11. Na grade de 14, acerta 14 de 18, e a árvore fica em 0,72, respondendo foundation model em 17 dos 18. Ela virou a regra fixa, sem aprender a escolher. Passo então às regras fixas.
### [Se perguntarem]
- **(G29)** O que é, afinal, tentar aprender a escolher? **R:** É tratar a escolha do modelo como um problema de classificação. Cada dataset é um exemplo, descrito por propriedades que se medem antes de treinar, e a resposta certa é a família que venceu nele. Com 18 datasets, sobram 17 exemplos para treinar em cada rodada do teste. Qualquer regra tirada de 17 exemplos é dominada pelo ruído de inversões individuais. *Âncora: cap. 5, seção 5.2; cap. 2, seção 2.6.*
- **(G31)** Por que a maioria sai de 0,44 para 0,78? **R:** Porque a linha de base não mede o roteador, mede o quão desequilibrado é o rótulo. No núcleo, as vitórias se dividiam em 8 para os foundation models e 5 para cada uma das outras famílias. Com a extensão, o TabFM tomou a vitória em seis datasets que antes eram de outra família, e os foundation models passaram a vencer em 14 de 18. *Âncora: cap. 5, seção 5.2; contagens: artefatos de validação LODO.*
- **(A54)** A linha de base é calculada fora da amostra, como o roteador? **R:** No código ela é a frequência da família majoritária nos 18 datasets. O banco de conferência refez a regra dentro do LODO e o resultado é idêntico, 0,44 e 0,78, porque a família majoritária continua a mesma em todas as rodadas. *Âncora: cap. 5, seção 5.2.*
- **(A53)** Por que só modelos simples como roteador? **R:** A dissertação dá a causa provável da falha, 17 exemplos por rodada, e delimita a conclusão a estas classes de roteador e a este N. Ela não justifica a escolha das classes. A minha leitura é que, com 17 linhas, um modelo flexível só decoraria. *Âncora: cap. 5, seção 5.2.*
- **(N37)** Então o 0,72 não mostra que o roteador quase funciona? **R:** Não. Ele acerta 13 dos 14 datasets em que os foundation models vencem e erra os quatro em que não vencem, e erra também o covertype, o único em que se afasta da regra. Não identifica nenhuma exceção. *Âncora: cap. 5, seção 5.2; artefatos de validação LODO.*
- **(A102)** De onde vem a ideia de prever o melhor algoritmo? **R:** Do problema de seleção de algoritmos, formulado por Rice em 1976, que a dissertação cita: prever o algoritmo vencedor a partir de meta-características do dataset. O que eu acrescento é o teste dessa sugestão com um N realista de 18 datasets, e o resultado negativo. *Âncora: cap. 2, seções 2.6 e 2.7; cap. 5, seção 5.2.*

## c8 · c8-classes · L1 · R
### [Tela]
"E não depende da classe do roteador": árvore de profundidade 2, árvore de profundidade 3, kNN (k = 3), regressão logística. "0 de 8 células vencem a maioria · a conclusão é não aprendível sob LODO, com estas classes, neste N, não uma impossibilidade geral."
### [Fala]
Uma objeção natural é que a árvore pequena seria fraca demais. Por isso repeti o teste com outras três classes de roteador: uma árvore um pouco mais funda, os três vizinhos mais próximos, que copiam a resposta dos datasets mais parecidos, e a regressão logística. São quatro roteadores em dois estudos, oito células. Nenhuma vence o palpite da maioria: zero de oito. Então a falha não é da árvore. E a frase que eu sustento é estreita: não aprendível neste teste, com estas classes, com este número de datasets. Não é uma impossibilidade geral. Sem roteador, olho as regras fixas.
### [Se perguntarem]
- **(A53)** Quanto cada classe acertou? **R:** Na grade de 14, árvore de profundidade 2 e kNN acertam 0,72, a árvore de profundidade 3, 0,67, e a logística, 0,56, contra 0,78 da maioria. No núcleo de 11, ficam entre 0,11 e 0,33, contra 0,44. Esses valores por classe vêm dos artefatos; a dissertação reporta o resumo, zero de oito. Não testei florestas, boosting nem meta-características mais ricas. *Âncora: cap. 5, seção 5.2; valores por classe: artefatos do repositório.*

## c8 · c8-pol · L1 · R
### [Tela]
Tabela "As políticas fixas, medidas", com regret médio e mediano nos estudos de 14 e de 11. Árvore (LODO): 0,051 e 0,000; 0,228 e 0,145. Sempre GBDT: 0,305 e 0,291; 0,249 e 0,168. Sempre DL: 0,313 e 0,349; 0,189 e 0,132. Sempre FM (oráculo dentro da família): 0,021 e 0,000; 0,115 e 0,018. Sempre TabFM (executável): 0,080 e 0,000. Sempre TabPFN (executável): 0,261 e 0,242; 0,115 e 0,018. A legenda diz: descritivo, escolhidas e medidas nos mesmos datasets.
### [Fala]
Esta é a tabela completa. Uma política fixa é uma regra que não aprende nada: sempre boosting, sempre rede, sempre foundation model. Para cada uma, o regret médio e o mediano, nos estudos de 14 e de 11 modelos. Na grade de 14, sempre boosting tem mediana 0,291, sempre rede, 0,349, e sempre foundation model, 0,000. As duas últimas linhas são as que um praticante consegue executar, com um modelo só. E a leitura é descritiva: as regras são escolhidas e medidas nos mesmos datasets. Destaco a linha que vence.
### [Se perguntarem]
- **(A55)** As políticas são escolhidas e medidas nos mesmos datasets. Isso não é otimista? **R:** É, e a dissertação diz isso. Só o que é aprendido pode ser testado fora da amostra. Uma política fixa não aprende nada: o regret dela descreve o que teria acontecido nestes datasets, e a melhor é escolhida nos mesmos datasets em que é medida. Por isso chamo a comparação de descritiva. Ela autoriza dizer que, neste benchmark, a família dos foundation models teve o menor regret; não autoriza prometer o mesmo num dataset novo. *Âncora: cap. 5, seções 5.1, 5.3 e 5.6.*
- **(N35)** Por que a linha da árvore agrega 17 datasets e as de boosting e rede, 18? **R:** Porque no helena nenhum foundation model roda, e as linhas da árvore e de sempre foundation model agregam os 17 em que a família participa. A árvore indicou essa família para o helena, então ali o regret dela não tem como ser calculado. Na taxa de acerto, o helena entra como erro. *Âncora: cap. 5, seção 5.3; artefatos de validação LODO.*
- **(N40)** A árvore tem regret médio 0,051, menor que 0,080 de sempre TabFM. Por que dizer que ela falha? **R:** Porque a tarefa dela é prever a família, e nisso ela fica abaixo do palpite da maioria. O regret baixo vem de ela responder foundation model em quase tudo e de a régua creditar o melhor dos dois foundation models, isto é, o oráculo. O 0,080 é de um modelo só, executável. Comparar os dois é comparar oráculo com política real. *Âncora: cap. 5, seção 5.3.*
- **(N39)** E sempre XGBoost, que linha teria? **R:** Não está na dissertação. Recalculado dos artefatos, na grade de 14: média 0,350, mediana 0,344, pior caso 0,705. *Âncora: recálculo sobre os resultados agregados do repositório.*

## c8 · c8-fixa · L1 · P
### [Tela]
"FM primeiro · mediana 0,000 · a melhor política fixa".
### [Fala]
Políticas fixas são regras que não aprendem nada: sempre boosting, sempre rede, sempre foundation model. Comparo as três pelo regret, nos mesmos 18 datasets, por isso de forma descritiva: conta o que teria acontecido aqui, sem promessa para um dataset novo. A de menor perda é foundation model primeiro, com regret mediano zero na grade de 14. Mas esse zero tem uma condição.
### [Se perguntarem]
- **(A55)** Essa é a política ótima? **R:** É a de menor regret neste benchmark, numa avaliação descritiva. As regras foram escolhidas e medidas nos mesmos datasets, então a ordem entre elas eu sustento aqui, e o valor do regret em dados novos não está garantido. Com 18 datasets, uma validação estatística fina do próprio arcabouço está fora de alcance, e a dissertação diz isso. *Âncora: cap. 5, seções 5.3 e 5.6.*
- **(A56)** O que é esse zero, exatamente? **R:** É o regret mediano do teto da família: em cada dataset, a linha fica com o melhor dos dois foundation models, sabendo qual foi. A média dessa linha é 0,021. Na tela seguinte eu separo esse teto da política que dá para executar. *Âncora: cap. 5, seção 5.3.*
- **(apoio)** O que quer dizer, na prática, regret mediano zero? **R:** Que em metade ou mais dos datasets o melhor modelo da grade é um foundation model, e por isso a linha da família fica com regret zero ali. *Âncora: cap. 5, seção 5.3.*
### [Cuidado]
- Não diga "política validada" nem "a política ótima". Diga "a de menor regret neste benchmark, de forma descritiva".

## c8 · c8-lim1 · L1 · P
### [Tela]
"Esse zero é o teto da família. A política executável tem pior caso 1,000." Abaixo: sempre TabFM: mediana 0,000 · média 0,080 · pior caso 1,000. A legenda acrescenta que a média fica acima até da árvore do LODO (0,051), que falha como preditor.
### [Fala]
Esse zero é de um oráculo, que escolhe depois de ver o resultado: em cada dataset, fica com o melhor dos dois foundation models. Executável é escolher um modelo antes e usar sempre. Sempre TabFM mantém a mediana zero, mas a média sobe para 0,080, e o pior caso é 1,000: no telco, é o último dos 14. Daí a regra: foundation model primeiro, comparado com um boosting ajustado. Até aqui, só o acerto contou.
### [Se perguntarem]
- **(A56)** O que é oráculo e o que é executável? Por que o pior caso 1,000 importa? **R:** Oráculo é uma escolha feita com informação que não se tem na prática, como o resultado no próprio teste; serve de teto, não de política. Executável é um único modelo escolhido antes. O pior caso importa porque a mediana esconde a cauda: quem adota a regra num problema novo não sabe se está no caso típico ou no pior. Regret 1,000 quer dizer último dos 14 naquele dataset; é posição na régua, não magnitude em AUC. *Âncora: cap. 2, seção 2.6; cap. 5, seção 5.3.*
- **(N38)** A média 0,080 é um problema espalhado ou um dataset só? **R:** É quase um dataset só. O TabFM é o melhor modelo em 13 dos 17 datasets em que roda, com regret zero. Nos outros quatro, três têm perda pequena e o telco tem a perda máxima, que responde por cerca de três quartos da soma. *Âncora: cap. 5, seção 5.3; `regret_executable.csv`.*
- **(N40)** A média 0,080 fica acima do 0,051 da árvore. A árvore é melhor? **R:** Não. O 0,051 herda o crédito de oráculo: a árvore responde foundation model em quase tudo e a régua lhe dá o melhor dos dois. Como preditor de família, ela fica abaixo do palpite da maioria. A dissertação mostra os dois números lado a lado para não esconder isso. *Âncora: cap. 5, seção 5.3.*
- **(G31)** "FM primeiro" e "sempre TabFM" são a mesma coisa? **R:** Não. A linha sempre foundation model da tabela é o oráculo dentro da família, com média 0,021 e mediana 0,000. Sempre TabFM é a política executável, com média 0,080, mediana 0,000 e pior caso 1,000 no telco. Sempre TabPFN tem média 0,261 e mediana 0,242. *Âncora: cap. 5, seção 5.3.*
### [Cuidado]
- Não diga "o regret do foundation model é zero". Diga "o regret mediano do teto da família é zero; a política executável, sempre TabFM, tem média 0,080 e pior caso 1,000".
- Não diga "FM primeiro" sem o complemento. Diga "foundation model primeiro, comparado com um boosting ajustado".

## c8 · c8-pior · L1 · R
### [Tela]
"O pior caso tem nome": telco_customer_churn, o TabFM fica em último entre 14 · com a coluna TotalCharges numérica, sobe para a melhor AUC do dataset · o pior caso é sensível ao pré-processamento, e a recomendação inclui comparar com um GBDT ajustado.
### [Fala]
O pior caso tem nome: o telco, um dataset de evasão de clientes. Ali o TabFM fica em último entre os 14. A causa mais visível é uma coluna, a TotalCharges, que chega como texto e foi tratada como categórica, com 6.531 níveis. Quando reavaliei os 14 modelos com essa coluna numérica, os outros quase não mudaram, e o TabFM subiu de 0,8233 para 0,8515 de AUC, a melhor entre os 14. Isso corta para os dois lados: o pior caso não é uma fraqueza em evasão, mas um detalhe de tipo de coluna derruba um modelo usado sem ajuste. Daí a comparação obrigatória com um boosting. Agora entra a latência.
### [Se perguntarem]
- **(N38)** Com a coluna numérica, o pior caso some. Por que manter o 0,080 e o 1,000? **R:** Porque foi o que o protocolo mediu. A reavaliação com a coluna numérica é uma análise de sensibilidade declarada nas limitações: a AUC dos outros modelos muda de −0,003 a +0,006 e a do TabFM sobe 0,028. Eu reporto o número do protocolo e a sensibilidade lado a lado. *Âncora: cap. 3, seção 3.9; cap. 5, seção 5.3.*
- **(A56)** Regret 1,000 quer dizer que o TabFM perde por muito em AUC no telco? **R:** Não. Quer dizer que é o último dos 14 naquele dataset. A régua é relativa à distância entre o melhor e o pior do dataset, e ali essa distância é estreita. *Âncora: cap. 5, seções 5.1 e 5.3.*
### [Cuidado]
- Não diga "o TabFM é ruim em churn". Diga "o último lugar no telco é sensível ao tratamento de uma coluna".

## c8 · c8-eqs · L1 · P
### [Tela]
"E quando a latência entra na conta?", com a fórmula S = w · r_acc + (1 − w) · r_lat. Abaixo: ranks normalizados em [0, 1] · w varre de 1 (só acurácia) a 0 (só latência) · hipótese H-W1: existe w* < 1 a partir do qual "sempre GBDT" supera "sempre FM".
### [Fala]
Cada modelo ganha uma nota que mistura a sua posição em acerto e em latência, as duas entre 0 e 1. O peso w diz quanto vale o acerto; o resto vale a latência. Em w igual a 1, só acerto; em 0, só velocidade. O estudo, o E2, tinha hipótese escrita antes do resultado: abaixo de algum w, sempre boosting passa sempre foundation model. Importa onde.
### [Se perguntarem]
- **(A57)** O que são w, os ranks normalizados e a grade de 0,1? **R:** O rank é a posição do modelo no dataset, em acerto ou em latência, reescalada para ficar entre 0 e 1, com 0 para o melhor. O peso w é quanto vale o acerto. A grade de 0,1 são os 11 valores de w, de 1,0 a 0,0, fixados no desenho. Numa grade, só sei entre quais dois pontos a virada ocorre, e por isso falo em faixa. Num exemplo inventado: um modelo segundo em acerto e último em latência passa a perder de um sexto em acerto e primeiro em latência quando w cai de 0,8 para 0,7. *Âncora: cap. 5, seção 5.4.*
- **(A57)** Por que posições e não microssegundos? De onde vem o rank de latência? **R:** Porque as latências diferem por quatro a cinco ordens de grandeza, e uma escala cardinal seria dominada por elas. O custo é que o rank ignora se o mais lento é duas vezes ou cem mil vezes mais lento. A latência entra por um substituto: a medição do adult, a única disponível para os 14 modelos sob protocolo idêntico. *Âncora: cap. 5, seção 5.4.*
- **(N41)** A hipótese H-W1 podia falhar? **R:** Era quase certo que não, e eu reconheço. Com peso só na latência, o foundation model é dos mais lentos e o boosting o mais rápido, então em algum ponto as curvas tinham de se cruzar. O que o E2 informa não é que existe um cruzamento, é onde ele está, e para a posição eu não registrei valor de antemão. *Âncora: cap. 5, seção 5.4.*
### [Cuidado]
- Não diga "pré-registrado" para o E2. Diga "análise registrada: desenho escrito antes da leitura, sem carimbo de tempo independente".
- Não apresente "H-W1 confirmada" como achado forte. Diga "o achado é a posição do cruzamento, que vem cedo".

## c8 · c8-e2 · L1 · R
### [Tela]
Gráfico com as curvas de regret de quatro políticas (DL, FM, GBDT e árvore; FM e árvore quase coincidem) em função do peso. Marcador: "w = 1,0 · melhor política: sempre FM · 0,000".
### [Fala]
Este é o gráfico do E2. No eixo horizontal está o peso do acerto, e cada curva é o regret mediano de uma política. Quanto mais baixa a curva, melhor. Começo na ponta em que só o acerto conta, w igual a 1: a melhor política é sempre foundation model, com regret zero. A curva da árvore quase coincide com a dela, pelo motivo que já vimos: a árvore responde foundation model em quase tudo. A partir daqui o peso desliza de 1 para 0, e a cada passo a latência pesa um pouco mais.
### [Se perguntarem]
- **(N42)** Em w = 1, o regret de sempre boosting aqui é 0,231, e na tabela das políticas fixas é 0,291. Qual vale? **R:** Os dois, cada um na sua régua. Na tabela, o regret é medido na escala da métrica. No E2, é medido sobre posições, mesmo quando todo o peso está no acerto. Por isso a ponta do gráfico não reproduz a tabela, e o texto avisa disso. O 0,231 foi lido dos artefatos. *Âncora: cap. 5, seção 5.4; valor em w = 1: artefatos do E2.*
- **(N40)** Por que a curva da árvore quase coincide com a de sempre foundation model? **R:** Porque, com 14 modelos, a árvore indica foundation model em quase todo dataset e recebe o mesmo crédito de teto da família. Não é vitória do roteador. *Âncora: cap. 5, seções 5.3 e 5.4.*

## c8 · c8-e2 · L2 · R
### [Fala]
Mesma tela; sigo.

## c8 · c8-e2 · L3 · R
### [Fala]
Mesma tela; sigo.

## c8 · c8-e2 · L4 · R
### [Fala]
Mesma tela; sigo.

## c8 · c8-e2 · L5 · R
### [Tela]
O mesmo gráfico, com o marcador no outro extremo do eixo. A legenda diz: no outro extremo, só latência, sempre GBDT; a questão é onde a recomendação vira.
### [Fala]
Agora estou na outra ponta, em que só a latência conta. Aqui a melhor política é sempre boosting, com regret zero, porque o XGBoost é o modelo mais rápido. E sempre foundation model chega a 0,846, quase o pior possível. Então as duas pontas têm vencedores opostos, e em algum lugar do caminho a recomendação precisa virar. Que existe uma virada não é surpresa. A informação está em saber onde ela fica: perto da ponta do acerto ou perto da ponta da latência. É o que a próxima tela responde.
### [Se perguntarem]
- **(N43)** A virada é do foundation model direto para o boosting? **R:** Não exatamente. Pela mediana, em w igual a 0,8 a política de menor regret é sempre rede, com 0,035, seguida de sempre boosting, com 0,067. Só de 0,6 para baixo sempre boosting fica com mediana zero. A leitura correta é que a recomendação deixa de ser o foundation model. *Âncora: cap. 5, seção 5.4.*

## c8 · c8-virada · L1 · P
### [Tela]
"Com 10 a 20% do peso na latência, a recomendação vira." Abaixo: mediana · ranks · grade de 0,1 · H-W1 confirmada, e cedo: "sempre FM" só é ótima para w ≥ 0,9 · em w = 0,8: sempre DL 0,035, sempre GBDT 0,067, sempre FM 0,096.
### [Fala]
E vira cedo. Pela mediana, sempre foundation model só é a melhor política com w de 0,9 para cima; em 0,8 já perde. Basta a latência ter 10 a 20% do peso. Ali quem lidera são as redes, não o boosting. Dois limites: falo de posições, não de microssegundos, e é análise registrada, sem carimbo de tempo independente. Lição: a latência vem primeiro.
### [Se perguntarem]
- **(N43)** Quando vira em w = 0,8, vira para quem? **R:** Pela mediana, para sempre rede, com 0,035, seguida de sempre boosting, com 0,067; o foundation model fica em 0,096. Em 0,7 as duas quase empatam, e só de 0,6 para baixo o boosting fica com mediana zero. A hipótese registrada era sobre o boosting passar o foundation model, e isso acontece. A família das redes aparece ali porque a régua credita o melhor de nove modelos, alguns muito rápidos; essa explicação é leitura minha, e os valores em 0,7 vêm dos artefatos. *Âncora: cap. 5, seção 5.4; valores em w = 0,7: artefatos do E2.*
- **(A57)** Por que a mediana dá 10 a 20% e a média 20 a 30%? **R:** Pela média, em w igual a 0,8 sempre foundation model ainda é a melhor, com 0,119 contra 0,143 e 0,146, e só perde em 0,7. A dissertação reporta os dois números. A manchete usa a mediana porque a hipótese foi registrada sobre o regret mediano. Por que a média segura um passo a mais, a dissertação não explica; a minha leitura é que a média é puxada pelos datasets em que o foundation model ganha com folga. *Âncora: cap. 5, seção 5.4.*
- **(A57)** A faixa depende da normalização? **R:** Depende. Trocando posições por valores normalizados por mínimo e máximo, a virada vai para 21% com a latência em logaritmo e 31% em escala linear, contra 17% por posições na mesma grade fina, de 0,01. A leitura que se mantém nas três é que um peso minoritário na latência basta, e a normalização do desenho é a que vira mais cedo. *Âncora: cap. 5, seções 5.4 e 5.6.*
- **(N41)** Então a confirmação de H-W1 é trivial? **R:** A existência do cruzamento era quase certa. O resultado informativo é a posição: ele vem cedo, e continua sendo um peso minoritário quando troco a normalização. *Âncora: cap. 5, seção 5.4.*
- **(apoio)** Quais são os três valores em w = 0,8? **R:** Pela mediana, sempre rede 0,035, sempre boosting 0,067 e sempre foundation model 0,096. *Âncora: cap. 5, seção 5.4.*
### [Cuidado]
- Não diga "com 20% de latência o GBDT vence". Diga "com 10 a 20% do peso na latência, o foundation model deixa de ser a melhor política; pela mediana, em 0,8 e 0,7 quem lidera é sempre rede".
- Não diga "com 10% de latência a recomendação vira". Diga "entre 10 e 20%, na grade de 0,1".
- Não diga "pré-registrado". Diga "análise registrada".

## c8 · c8-media · L1 · R
### [Tela]
"Pela média, a virada vem com 20 a 30% do peso": em w = 0,8, "sempre FM" ainda é a melhor (0,119 contra 0,143 e 0,146) e só perde em w = 0,7 (0,243 contra 0,105 do GBDT).
### [Fala]
A faixa de 10 a 20% vale para a mediana, que olha o dataset típico. Se eu resumir pela média, a virada vem um passo depois. Em w igual a 0,8, sempre foundation model ainda é a melhor política: 0,119, contra 0,143 de sempre boosting e 0,146 de sempre rede. Em 0,7 ela perde: 0,243, contra 0,105 do boosting. Então, pela média, a virada fica entre 20 e 30% do peso na latência. Eu mostro os dois resumos para não escolher o mais conveniente. Nos dois, um peso minoritário basta. Falta dizer o que qualifica essa faixa.
### [Se perguntarem]
- **(A57)** Qual dos dois números eu devo citar? **R:** Os dois, dizendo qual é qual. A hipótese foi registrada sobre o regret mediano, e por isso a manchete é 10 a 20%. A média, 20 a 30%, entra como sensibilidade. *Âncora: cap. 5, seção 5.4.*

## c8 · c8-qual · L1 · R
### [Tela]
"O que qualifica a faixa": é uma afirmação sobre ranks, não sobre microssegundos · proxy de latência trocado por dois outros datasets: cruzamento idêntico · min-max em vez de ranks: 21% (log) e 31% (linear), contra 17% por ranks na grade fina de 0,01 (a mesma leitura dos 10 a 20%).
### [Fala]
Três coisas qualificam a faixa. Primeira: ela fala de posições. O rank não sabe se o modelo mais lento é duas vezes ou cem mil vezes mais lento. Segunda: a latência vem de um dataset de referência, o adult. Troquei pelas ordens medidas no credit_g e no cardiovascular, e o cruzamento é idêntico. Terceira: a normalização. Com valores normalizados no lugar de posições, a virada vai para 21% ou 31%, conforme a escala da latência. E o 17% da tela é a mesma leitura dos 10 a 20%, numa grade mais fina. Resta o rótulo do estudo.
### [Se perguntarem]
- **(A57)** Por que aparecem "10 a 20%" e "17%" para a mesma coisa? **R:** São duas grades. Na grade do desenho, de 0,1, sempre foundation model é ótima até w igual a 0,9 e já perde em 0,8: faixa de 10 a 20%. Numa grade fina, de 0,01, é ótima a partir de 0,83: a virada fica em 17%. É o mesmo resultado, localizado com mais resolução. *Âncora: cap. 5, seção 5.4.*
- **(A57)** O que muda quando o dataset de referência da latência é outro? **R:** O cruzamento não muda: sempre foundation model só é ótima com w de 0,9 para cima nos três casos. Só a zona em que sempre boosting tem mediana zero se desloca um passo, para um lado ou para o outro. A dissertação registra que esse deslocamento acompanha as posições intermediárias das redes e corre no sentido oposto ao que o registro antecipava. *Âncora: cap. 5, seção 5.4.*
- **(A57)** A análise com mínimo e máximo estava no desenho? **R:** Não. É uma análise posterior, declarada como tal, e troca as duas normalizações, a do acerto e a da latência. *Âncora: cap. 5, seção 5.4.*

## c8 · c8-rotulo · L1 · R
### [Tela]
"Análise registrada, não pré-registro": o desenho do E2 foi escrito antes da leitura, mas não há carimbo de tempo independente que o prove.
### [Fala]
Preciso dar o rótulo certo a esse estudo. Pré-registro é escrever e datar a hipótese e o critério de decisão antes de rodar o experimento, para o critério não ser escolhido depois do resultado. No E2, o desenho foi escrito antes de eu ler o resultado: a grade de pesos, as políticas e a métrica. Mas não há um carimbo de tempo independente que prove essa ordem. Por isso o rótulo correto fica um degrau abaixo: análise registrada. Prefiro o rótulo mais fraco e exato ao mais forte e discutível. Com isso, passo ao resumo dos 14 modelos.
### [Se perguntarem]
- **(A57)** Qual é a diferença prática entre análise registrada e pré-registro? **R:** No pré-registro, um terceiro consegue verificar que o critério veio antes dos dados. Na análise registrada, o desenho foi escrito antes da leitura do resultado, mas a prova independente da data não existe. Aqui há um agravante que eu declaro: as latências já estavam medidas quando o desenho foi escrito. *Âncora: cap. 5, seção 5.4.*

## c8 · c8-matriz · L1 · R
### [Tela]
Matriz de 14 modelos × 6 critérios medidos (desempenho, treino, ajuste, latência, robustez, interpretabilidade), com estrelas por terço. Notas: só o XGBoost tem três estrelas em todas as colunas · robustez pouco discriminante (10 modelos empatam) · interpretabilidade qualitativa, por família. Etiqueta [cap. 5, seção 5.1]. A legenda diz: três estrelas em tudo, na resolução de terços.
### [Fala]
Esta matriz resume os 14 modelos em seis critérios. Em cinco deles a estrela vem de dados: ordeno os modelos no critério e corto em terços. O terço melhor leva três estrelas, o do meio duas, o pior uma. A interpretabilidade é diferente: é um juízo qualitativo por família, declarado, não uma medida. Na resolução de terços, só o XGBoost tem três estrelas em todas as colunas. Mas terço é uma resolução grossa: dentro do terço de cima em desempenho, os foundation models estão à frente, e pagam com o terço de baixo em latência. A matriz descreve. Para decidir, uso o fluxograma.
### [Se perguntarem]
- **(A58)** Como a interpretabilidade foi pontuada? **R:** Não foi medida. É uma atribuição qualitativa por família: três estrelas para os boostings, porque explicações por atribuição são comumente aceitas em prática regulada, duas para o FT-Transformer, o SAINT e o TabNet e uma para o resto. A dissertação diz que um comitê de boosting não é intrinsecamente interpretável, e que quem precisa disso deve olhar árvores rasas ou modelos aditivos, fora deste benchmark. Nenhum método de explicação foi rodado no trabalho. *Âncora: cap. 5, seções 5.1, 5.5 e 5.6; regra por modelo: `scripts/decision_matrix.py` (e97d6a6).*
- **(A58)** Por que a robustez discrimina pouco? **R:** Porque a robustez é o pior rank que o modelo teve em alguma dobra de algum dataset. Basta uma dobra ruim. Dez dos 14 modelos empatam no pior rank possível, e o empate esvazia o terço do meio. É um critério fraco neste elenco, e a dissertação declara isso. *Âncora: cap. 5, seções 5.1 e 5.6.*
- **(N44)** A matriz põe o XGBoost com três estrelas em tudo, e o fluxograma diz foundation model primeiro. Não é contraditório? **R:** Não, porque respondem a perguntas diferentes. A matriz divide os modelos em terços, e o XGBoost é o único no terço de cima em todos os critérios. Dentro do terço de cima em desempenho, os foundation models estão à frente, ao custo do terço de baixo em latência. Se a latência não é restrição, foundation model primeiro. Se é, a matriz explica por que o boosting sobra. *Âncora: cap. 5, seções 5.1 e 5.5.*
- **(N39)** Três estrelas em tudo quer dizer menor regret? **R:** Não. Quer dizer nenhum critério fraco, incluindo custo, latência e explicações. A linha sempre XGBoost não está calculada no texto; a régua dela é a mesma da Tabela 5.2. *Âncora: cap. 5, seção 5.1.* [PENDENTE do autor: números fora até haver a política `sempre-xgboost` versionada em `regret_executable.csv` (decisão de gerar o CSV); quando houver, usar a base de 17 conjuntos, como o sempre TabFM.]
### [Cuidado]
- Não diga "o XGBoost é o default seguro" nem "o XGBoost é o melhor modelo". Diga "é o único com três estrelas em tudo, na resolução de terços".
- Não diga "GBDT é interpretável". Diga "tem explicações por atribuição comumente aceitas; não é intrinsecamente interpretável".
- Não some estrelas. A matriz não tem pesos e não foi avaliada como regra de decisão.

## c8 · c8-fluxo · L1 · P
### [Tela]
Fluxograma em cascata: latência em microssegundos? · limite arquitetural: mais de 10 classes? · explicações auditáveis? · nenhuma restrição: FM primeiro, comparado com um GBDT ajustado · interseção: mais de 10 classes e auditável, sobram os GBDTs · contexto maior que o nativo não exclui: o modelo roda com contexto subamostrado.
### [Fala]
O que os estudos sustentam não é uma previsão de quem ganha, e sim restrições que confiro antes de treinar, em cascata. A previsão precisa sair em microssegundos por linha? O foundation model nativo fica fora. Mais de dez classes? Também fora. Exige explicações auditáveis? Boosting. Nada disso? Foundation model primeiro, comparado com um boosting ajustado. Falta dizer o que ele é.
### [Se perguntarem]
- **(G30)** Então é uma cascata em que eu paro quando uma condição bate? **R:** Sim. São perguntas em ordem, e a primeira restrição que valer indica a família que ainda cabe. Se mais de uma valer, fica a interseção: mais de dez classes e explicações auditáveis deixam os boostings. O fluxograma em si não foi avaliado como política; é a síntese dos três estudos, e eu detalho isso na próxima tela. *Âncora: cap. 5, seção 5.5.*
- **(N45)** Por que a latência é a primeira pergunta, e o que significa "contexto maior que o nativo não exclui"? **R:** A latência vem primeiro por dois resultados medidos: o foundation model custa de quatro a cinco ordens de grandeza a mais para servir, e no E2 um peso minoritário na latência já lhe tira a recomendação. A ordem das perguntas não foi testada contra outra ordem. E contexto maior não exclui porque uma tabela com mais linhas que o limite ainda pode usar o foundation model, sobre uma amostra da tabela, como fiz no benchmark. *Âncora: cap. 5, seções 5.4 e 5.5.*
- **(N21)** O limite de 10 classes vira regra? E o limite de linhas? **R:** O de classes vira: mais de dez classes é uma exclusão estrutural objetiva dos foundation models, e a recomendação passa a ser um boosting ou uma rede recente, conforme a tarefa. O de linhas não exclui: o modelo roda com contexto subamostrado, com teto de 50 mil linhas, como no benchmark. Uma coisa o modelo não aceita; a outra ele aceita, com perda possível de informação. A regra das classes vale para as versões que eu fixei. *Âncora: cap. 5, seção 5.5; cap. 7 (Tabela 7.1); cap. 3, seção 3.3.*
- **(G28)** Como eu aplicaria isso a um caso, por exemplo precificar produtos num supermercado? **R:** É um exemplo meu, a dissertação não tem esse caso. Prever preço é regressão. A previsão precisa sair em microssegundos por item? Se sim, boosting nativo; se pode rodar em lote, sigo. Classes não se aplicam. Há exigência regulatória de explicação? Se não, foundation model primeiro, com um XGBoost ajustado ao lado. A justificativa que o fluxograma dá é a restrição que decidiu, não uma previsão de quem vai ganhar. *Âncora: cap. 5, seção 5.5.*
### [Cuidado]
- Não diga "o fluxograma recomenda o melhor modelo". Diga "o fluxograma indica a família que as restrições ainda admitem".
- A legenda fala em quatro perguntas. Ao narrar, diga "três perguntas de restrição e um caso padrão, o de nenhuma restrição ativa".
- Não esqueça, se perguntarem de uso real: os dois foundation models têm licença não comercial, e a do TabPFN-2.5 proíbe destilar das suas saídas um modelo competitivo.

## c8 · c8-lim2 · L1 · P
### [Tela]
"O fluxograma é uma síntese dos três estudos, não uma política avaliada." Rodapé: o que fica desta cena, decidir por restrições verificáveis antes de treinar. A legenda diz: avaliados foram o roteador, as políticas fixas e o E2.
### [Fala]
O fluxograma é síntese, não uma política que eu testei. Avaliei três coisas: o roteador, fora da amostra, que falhou; as políticas fixas, de forma descritiva; e a virada com a latência, em análise registrada. Ele junta as três a duas restrições que nenhum estudo mede: classes e explicações auditáveis. Sobra o obstáculo da latência, e a próxima cena mede um caminho: a destilação.
### [Se perguntarem]
- **(A59)** O título promete um "Evaluated Decision Framework", mas o fluxograma não foi avaliado. O que, exatamente, foi avaliado? **R:** A palavra vale para os componentes do arcabouço, não para o fluxograma final. Avaliei três coisas: o roteador aprendido, fora da amostra, que falha; as políticas fixas, por regret, de forma descritiva, nos mesmos datasets; e o ponto em que a recomendação vira quando a latência entra na conta, em análise registrada. O fluxograma junta esses três estudos com duas restrições que nenhum deles mede, e a dissertação diz que ele é síntese em todos os lugares em que o apresenta. Se a banca sugerir mudar o título: [RESPOSTA DO AUTOR]. *Âncora: cap. 1, seção 1.4; cap. 5, seções 5.1, 5.2, 5.5 e 5.6; cap. 7.*
- **(G35)** No começo ficou pendente a contribuição 3. Pode fechá-la? **R:** Eram três rótulos. Roteador negativo sob LODO: tentei aprender a escolher a família e, em datasets não vistos, ele perde para o palpite da maioria. Políticas por regret: sem roteador, comparei regras fixas, e foundation model primeiro tem a menor perda, com a ressalva de que o zero é um teto e a versão executável tem pior caso 1,000. E2: com 10 a 20% do peso na latência, o foundation model deixa de ser a melhor política. O que sobra é um fluxograma de restrições, que é síntese. *Âncora: cap. 5, seção 5.6; cap. 7.*
- **(G30)** Seguir o fluxograma dá menor regret que outra regra? **R:** Isso eu não posso afirmar. O fluxograma não foi testado como política, e com 18 datasets uma validação estatística fina do próprio arcabouço está fora de alcance. Ele também é datado: a diferença entre os estudos de 11 e de 14 modelos é a demonstração. *Âncora: cap. 5, seções 5.5 e 5.6.*
### [Cuidado]
- Não diga "fluxograma validado" nem "arcabouço validado". Diga "o fluxograma é síntese; avaliados foram o roteador, as políticas fixas e o E2".
- Não defenda o título de forma defensiva e não anuncie mudança de título: a decisão é sua e ainda não foi tomada.
- Não diga "a destilação resolve a latência". Diga "a destilação mede um caminho, num enquadramento delimitado".

## c8 · c8-r-avaliado · L1 · R · NOVA
### [Tela]
Título "O que 'avaliado' cobre, e o que não". Mini-tabela de quatro linhas: roteador aprendido, fora da amostra (LODO), falha · políticas fixas, descritivo, nos mesmos datasets, FM primeiro: mediana 0,000 (teto) · inversão por latência (E2), análise registrada, vira com 10 a 20% · fluxograma, não avaliado, síntese.
### [Fala]
Esta tabela separa o que cada peça recebeu de avaliação. O roteador aprendido teve o teste mais duro, fora da amostra, e falhou. As políticas fixas foram comparadas de forma descritiva, nos mesmos datasets, e o zero de foundation model primeiro é um teto. A virada com a latência veio de uma análise registrada: 10 a 20% do peso, pela mediana. E o fluxograma não foi avaliado: ele junta os três estudos e duas restrições que nenhum deles mede. Quando eu digo arcabouço avaliado, é a essas três primeiras linhas que me refiro. Sigo para a destilação.
### [Se perguntarem]
- **(A59)** Em que sentido a palavra "avaliado" se sustenta, e onde ela fica frágil? **R:** Sustenta-se porque o arcabouço foi exposto a um teste em que podia falhar, uma parte dele falhou e foi retirada: o arcabouço não contém preditor de família vencedora. A forma final, restrições em vez de previsão, é consequência dessa avaliação. Fica frágil porque só um componente teve teste fora da amostra, e a parte positiva é descritiva. A dissertação delimita o alcance em cada lugar em que usa a palavra. Sobre manter ou mudar o título: [RESPOSTA DO AUTOR]. *Âncora: cap. 1, seção 1.4; cap. 5, seções 5.1, 5.2 e 5.5; cap. 7.*
- **(A59)** O fluxograma vai ser testado em datasets novos? **R:** A dissertação não lista esse teste entre os trabalhos futuros; o item mais próximo é estender o E2 a mais critérios e a funções de utilidade levantadas com praticantes. Se quiser oferecer esse teste como próximo passo: [RESPOSTA DO AUTOR]. *Âncora: cap. 7 (trabalho futuro).*
- **(G28)** Então não existe um roteador no arcabouço? **R:** Não. A árvore fica no trabalho como ilustração descritiva das inversões entre famílias, nunca como preditor. O que se entrega é o fluxograma de restrições e a tabela de perfis de uso da conclusão. *Âncora: cap. 5, seção 5.2; cap. 7 (Tabela 7.1).*
- **(G30)** Qual é o único componente avaliado fora da amostra? **R:** O roteador. A dissertação diz que a árvore é o único componente do arcabouço avaliado sob LODO. As políticas fixas são descritivas, e o E2 é análise registrada. *Âncora: cap. 5, seção 5.2.*
- **(G35)** Em uma frase, o que é a contribuição 3? **R:** Um arcabouço de decisão cujo componente aprendido falha sob LODO, cujas políticas fixas são comparadas de forma descritiva pelo regret e cujo ponto de inversão por latência é localizado pelo E2. É a formulação mais conservadora do próprio texto. *Âncora: cap. 7 (contribuições).*
### [Cuidado]
- Não diga que testar o fluxograma em datasets novos é trabalho futuro da dissertação: ela não lista esse item. Se oferecer o teste, diga como proposta sua.

---

# Cena 9: A recuperação: destilação

> Tempo do caminho principal: 8,0 min · 16 paradas principais · 30 de reserva
> Ideia da cena em uma frase: um aluno barato aprende do professor caro uma parte pequena da forma da distribuição prevista (16 de 20 datasets, p ≈ 0,019, de 12 a 19% de retenção mediana, cobertura fora da faixa em 10 de 20), não aprende a média, e isso vira uma regra de quando destilar, com os limites ditos na mesma fala.
> De onde venho e para onde vou: venho da cena 8, em que a latência decide a escolha e o líder de acerto fica caro demais para servir; vou para a cena 10, que põe este resultado no tamanho certo diante da literatura.

## c9 · c9-cap · L1 · P
### [Tela]
Cartela da cena 9: "A recuperação: destilação". Pergunta em destaque: quanto do professor caro cabe num aluno barato?
### [Fala]
O modelo que mais acerta é o mais caro de servir. Destilação é treinar um modelo barato, o aluno, para imitar as respostas de um modelo caro, o professor. Minha terceira pergunta de pesquisa: quanto do professor cabe no aluno? Adianto: uma parte pequena, e só de um tipo. Começo pelo custo.
### [Se perguntarem]
- **(G19)** A destilação em comitê de árvores parece a parte mais original. Ela está nas perguntas de pesquisa? E qual é o tamanho real do resultado? **R:** Está, é a terceira pergunta. O professor é o TabPFN, versão 2.5, e o aluno é um XGBoost, um comitê de árvores, com 19 saídas. O que eu afirmo é medido e modesto: o aluno fica com 12 a 19% da vantagem do professor, na mediana, e vence o controle em 16 de 20 datasets. A previsão pontual não se transfere e a cobertura fica fora da faixa em 10 de 20. É uma contribuição original delimitada, a primeira evidência desse tipo até onde alcançam as minhas buscas datadas. *Âncora: cap. 1, seção 1.3; cap. 6, seções 6.1, 6.4 e 6.10.*
### [Cuidado]
- Não diga "breakthrough" nem "primeira destilação de foundation model tabular". Diga "contribuição original delimitada: parte da forma da distribuição passa para o aluno, de 12 a 19% na mediana, em 16 de 20 datasets, com a cobertura fora da faixa em 10 de 20".
- Não diga "o aluno aprende o que o professor sabe". Diga "parte do que o professor sabe sobre a forma da distribuição prevista".

## c9 · c9-regua · L1 · P
### [Tela]
Uma régua de latência em microssegundos por linha: XGBoost 0,33, o alvo de cerca de 10², TabFM 43.262. Abaixo, a população: 20 datasets de regressão, 5 do benchmark e 15 da suíte CTR23.
### [Fala]
Latência é o tempo para prever uma linha. O XGBoost leva 0,33 microssegundo; o TabFM, líder de acerto, 43 mil. O meu alvo fica no meio: cerca de cem. Estudei só regressão, em 20 datasets: os 5 de regressão do benchmark e 15 da suíte CTR23. Antes de rodar, escrevi o que esperava.
### [Se perguntarem]
- **(A60)** Por que só regressão? E por que estes 20 datasets? **R:** Regressão, porque em classificação a destilação de foundation models tabulares já estava feita: o Pocket FM fez isso em 153 datasets. O que estava aberto era a regressão distribucional, em que o professor devolve uma distribuição inteira. Os 20 são os 5 de regressão do benchmark, onde as hipóteses foram registradas, mais 15 da suíte OpenML-CTR23, escolhidos por uma regra de tamanho, de 3 mil a 100 mil linhas. Essa regra foi fixada na leitura do meio, não no pré-registro, e alcançava 19 datasets; os quatro omitidos foram medidos depois e o veredito não muda. *Âncora: cap. 6, seções 6.1 e 6.2; cap. 2, seção 2.7; nomes dos quatro omitidos no relatório estendido.*
- **(N46)** O XGBoost serve a 0,33 microssegundo por linha e o aluno, que também é um XGBoost, a cerca de cem. Por quê? **R:** O 0,33 é de um XGBoost pontual de classificação, medido no adult. O aluno tem 19 saídas, uma por quantil. Nas medições da fronteira, o XGBoost pontual do mesmo pipeline serve a 3 a 5 microssegundos por linha e o de 19 quantis a 99 a 169. A dissertação reporta essas latências e não decompõe a causa. A minha leitura, pelo código, é que cada saída tem o seu próprio conjunto de árvores; é inferência, nenhum modelo foi inspecionado. *Âncora: cap. 6, seção 6.5; recalculado dos artefatos (`results/distillation/pareto.csv`).*
### [Cuidado]
- Não diga "o aluno é tão rápido quanto um XGBoost". Diga "o aluno serve a cerca de cem microssegundos por linha, centenas de vezes acima do XGBoost pontual e muito abaixo do foundation model".

## c9 · c9-hip · L1 · P
### [Tela]
Título "Registrado antes de qualquer resultado" e três rótulos: H1, ponto; H2, distribuição, com cobertura; H3, Pareto. Rodapé: fixadas nos 5 datasets centrais antes de qualquer execução.
### [Fala]
Pré-registrar é escrever a hipótese e o critério antes de ver o resultado. Em 15 de julho de 2026 registrei três. H1: a previsão pontual, um número só, se transfere. H2: a distribuição se transfere com cobertura, isto é, os intervalos contêm o valor real na frequência prometida. H3: há uma faixa de latência em que o aluno supera o professor comprimido. Nenhuma se confirmou como escrita. Ao desenho.
### [Se perguntarem]
- **(A61)** O que diziam exatamente as três hipóteses? **R:** H1: o aluno pontual retém pelo menos metade da vantagem de RMSE do professor em pelo menos 3 dos 5 datasets. H2: o aluno de quantis vence o controle em CRPS e a sua cobertura de 80% e de 90% fica a no máximo 5 pontos percentuais do nominal. H3: existe uma faixa de latência, até cerca de cem microssegundos por linha, em que o aluno domina o professor de contexto reduzido. Os vereditos: H1 refutada, H2 não confirmada como conjunção, H3 não confirmada como registrada. Os enunciados completos estão na tela de reserva seguinte. *Âncora: cap. 6, seção 6.2 (tabela de hipóteses); pré-registro em `docs/desenho-experimental-destilacao.md`.*
- **(N55)** As hipóteses do pré-registro são exatamente as da tabela da dissertação? **R:** Sim, a tabela traz as cláusulas completas. A H1 tem também uma cláusula de latência, até 10 microssegundos por linha, que o aluno pontual cumpre; o que falha é a retenção. A H2 pede cobertura de 80 e de 90%: o 10 de 20 é do intervalo de 80%, e o de 90%, medido só nos cinco centrais, fica na faixa em 2 de 5. Nenhuma das duas cláusulas muda o veredito. *Âncora: cap. 6, seções 6.2 e 6.4; pré-registro.*
### [Cuidado]
- Não diga "tudo foi pré-registrado". Diga "as três hipóteses foram registradas antes de qualquer execução; o teste de sinal e a regra de escolha dos 15 datasets extras foram fixados depois, na leitura do meio, e isso está declarado".

## c9 · c9-r-hip · L1 · R · NOVA
### [Tela]
Título "H1, H2 e H3, como registradas". H1: aluno pontual retém ≥ 50% da vantagem de RMSE em ≥ 3/5. H2: destilado vence o controle em CRPS, com cobertura de 80% e de 90% a ±5 p.p. do nominal. H3: existe uma faixa de latência em que o aluno domina o professor comprimido. Vereditos: H1 refutada (0 de 5); H2 e H3 não confirmadas como registradas.
### [Fala]
Aqui estão as três hipóteses por extenso. H1: o aluno pontual retém pelo menos metade da vantagem de RMSE do professor, em pelo menos 3 dos 5 datasets. H2: o aluno destilado vence o controle em CRPS, e a sua cobertura de 80% e de 90% fica a no máximo 5 pontos percentuais do nominal. H3: existe uma faixa de latência em que o aluno domina o professor comprimido. Os vereditos: H1 refutada, zero de cinco; H2 e H3 não confirmadas como registradas. O teste de sinal e a regra de escolha dos datasets extras vieram depois, na leitura do meio. Volto ao desenho.
### [Se perguntarem]
- **(A61)** O que foi fixado antes e o que foi fixado depois? **R:** Antes de qualquer execução, em 15 de julho: as três hipóteses e os seus limiares, nos 5 datasets centrais, e o compromisso de reportar resultados negativos. Na leitura do meio, com 15 datasets: o teste de sinal como instrumento confirmatório, a regra de elegibilidade da extensão e a hipótese do logaritmo para caudas pesadas. A E3 foi registrada antes de qualquer leitura; a E1, com a execução já iniciada. Tudo isso está declarado no capítulo. *Âncora: cap. 6, seção 6.2; `docs/desenho-experimental-destilacao.md`.*
- **(N55)** A H2 registrada falava em cobertura de 80 e de 90%. O 10 de 20 é de qual intervalo? **R:** É do intervalo de 80%. A dissertação declara que o de 90% foi medido só nos cinco centrais, onde fica na faixa em 2 de 5; nos 15 da extensão não foi medido, e é uma limitação. Como a cláusula já falha em 80%, acrescentar a de 90% não poderia salvá-la. *Âncora: cap. 6, seção 6.4; pré-registro; `results/distillation/distill.csv`.*

## c9 · c9-prof · L1 · P
### [Tela]
Diagrama: o professor, TabPFN-2.5, rotula o pool; o aluno, um XGBoost de 19 saídas, aprende desses rótulos; o controle, o mesmo XGBoost, aprende dos rótulos reais. Rodapé corrigido: mesma arquitetura, mesmas features, mesmos hiperparâmetros; muda o alvo e, com ele, a perda.
### [Fala]
O professor é o TabPFN 2.5: devolve uma distribuição e rotula cada linha do pool, os 80% de dados de desenvolvimento. O aluno é um XGBoost, um comitê de árvores, de 19 saídas, treinado nesses rótulos. O controle é o mesmo XGBoost, com os mesmos atributos e hiperparâmetros, treinado nos rótulos reais. Muda o alvo e, com ele, a função de erro. Toda vitória do aluno é contra ele.
### [Se perguntarem]
- **(G33)** Então o aluno aprende o quê, de quem, e o que ganha? **R:** O aluno é um XGBoost com 19 saídas. Ele aprende do TabPFN, que olha cada linha do treino e devolve 19 quantis, a curva do que pode acontecer ali. O que ele ganha, contra um XGBoost idêntico treinado só nos rótulos reais: uma distribuição prevista um pouco melhor, de 1,4 a 2,8% de CRPS na mediana, respondendo em cerca de cem microssegundos por linha. O que não ganha: a previsão pontual não melhora e os intervalos não saem calibrados por construção. *Âncora: cap. 6, seções 6.1, 6.4 e 6.10; cap. 7, seção 7.1.*
- **(A62)** Por que um XGBoost como aluno? As 19 saídas são uma árvore só ou um modelo por quantil? **R:** XGBoost porque já é o modelo barato de referência do benchmark, com hiperparâmetros ajustados, e porque aceita trocar a função de perda, o que me dá o controle. No código, é um objeto XGBoost só, com uma árvore por saída em cada rodada: na prática, 19 conjuntos de árvores, um por quantil. Por isso as curvas podem se cruzar e são reordenadas. Por que XGBoost e não outro GBDT, a dissertação não discute. *Âncora: cap. 6, seção 6.1; cap. 2, seção 2.2; a estrutura das saídas é leitura de `scripts/distill.py`, não do texto.*
- **(A64)** Como o professor gera os quantis? **R:** Em regressão, a última camada do TabPFN devolve um histograma: a faixa do alvo é dividida em barras, com uma probabilidade em cada barra. Dessa distribuição se lê qualquer quantil; eu li 19. O professor roda com ensemble de 8 membros e contexto limitado a 50 mil linhas, a mesma política do benchmark. O número de barras a dissertação não informa, e eu não cito. *Âncora: cap. 2, seção 2.2; cap. 6, seção 6.1.*
- **(N47)** A destilação aqui usa temperatura, como em Hinton? **R:** Não. A temperatura amolece probabilidades de classe, e aqui a tarefa é regressão. O alvo do aluno são 19 valores na unidade do alvo, os quantis do professor, aprendidos por erro quadrático. O que sobra da ideia original é o princípio: a saída inteira do professor é um alvo mais rico do que o único valor observado. *Âncora: cap. 2, seção 2.3; cap. 6, seção 6.1.*
- **(A63)** Os dois braços diferem em duas coisas ao mesmo tempo, o alvo e a perda. Isso não confunde? **R:** Confunde em parte, e a dissertação declara. O efeito da perda sozinha não foi isolado. O que fiz foi refazer a busca de hiperparâmetros dos dois braços em separado: o placar ficou em 16 de 20 e a magnitude caiu pela metade. Detalho na tela das duas perdas. *Âncora: cap. 2, seção 2.4; cap. 6, seção 6.4.*
### [Cuidado]
- Não diga "os dois braços são idênticos, só muda o professor". Diga "mesma arquitetura, mesmos atributos e mesmos hiperparâmetros; muda o alvo e, com ele, a perda".

## c9 · c9-r-destila · L1 · R · NOVA
### [Tela]
Título "A destilação em uma tela". Quem ensina: TabPFN-2.5, que devolve 19 quantis para cada linha do pool. Quem aprende: um XGBoost de 19 saídas, treinado para reproduzir essas curvas. Ganha: CRPS 1,4 a 2,8% melhor na mediana, a cerca de 10² µs por linha. Não ganha: a previsão pontual, nem cobertura calibrada por construção.
### [Fala]
Se eu tivesse de resumir a destilação numa tela, seria esta. Quem ensina é o TabPFN-2.5, que devolve 19 quantis para cada linha do pool. Quem aprende é um XGBoost de 19 saídas, treinado para reproduzir essas curvas. O que o aluno ganha: um CRPS de 1,4 a 2,8% melhor na mediana, respondendo em cerca de cem microssegundos por linha. O que não ganha: a previsão pontual, nem intervalos calibrados por construção. A comparação é sempre com um XGBoost idêntico treinado nos rótulos reais. Sigo para a curva de quantis.
### [Se perguntarem]
- **(G32)** O item da destilação nas contribuições virou uma sopa de termos. O que é cada um? **R:** Um de cada vez. Destilação distribucional: o aluno aprende a curva inteira de quantis, não só um número. Resultado central: isso melhora o aluno em 16 de 20 datasets, com ganho pequeno. Negativo pontual: ensinar só a média não adianta. Fronteira de serviço: comparo três jeitos de baratear o professor na mesma régua. Ablação OOF, E1, TabFM como professor e regra de decisão têm cada um a sua tela nesta cena, e eu abro a que a banca quiser. *Âncora: cap. 1, seção 1.4; cap. 6, seções 6.3 a 6.9.*
- **(G33)** E a comparação é com quem? **R:** Sempre com o controle: um XGBoost idêntico, treinado nos rótulos reais. O aluno retém de 12 a 19% da vantagem do professor sobre esse controle, na mediana, em 16 de 20 datasets. Do professor ele continua longe, e a cobertura dele fica fora da faixa em 10 de 20. *Âncora: cap. 6, seção 6.4.*
- **(G19)** Como dizer isso em uma frase, sem exagero? **R:** "Parte da forma da distribuição prevista por um foundation model tabular passa para um aluno de árvores que serve a cerca de cem microssegundos por linha; o ganho é pequeno, e eu digo o tamanho inteiro." *Âncora: cap. 6, seção 6.10 (síntese).*

## c9 · c9-tabfmdist · L1 · R
### [Tela]
"O TabFM não pode ser o professor distribucional": a cabeça de regressão decodifica um único escalar. Usar a dispersão do ensemble de 8 membros como distribuição, em california (alvo binarizado): CRPS 0,524 contra 0,069 do TabPFN, cobertura de 16,3% a nominal de 80%.
### [Fala]
Uma pergunta natural: por que o professor não é o TabFM, que lidera em acerto? Porque em regressão ele devolve um número só, não uma distribuição. Tentei improvisar uma, usando a dispersão das 8 rodadas do ensemble dele. Ficou ruim: num dataset, o intervalo de 80% cobriu 16,3% dos casos, e o CRPS foi 0,524 contra 0,069 do TabPFN. As rodadas concordam demais entre si. O limite: foi um único dataset, e de alvo binarizado. Liderar no ponto não garante oferecer distribuição. Volto à curva.
### [Se perguntarem]
- **(A79)** Por que a dispersão do ensemble não serve de distribuição? **R:** Os 8 membros diferem só por perturbações da tabela, como permutações de colunas. A variação entre eles mede o quanto o modelo oscila, não o ruído do próprio alvo. O intervalo de 80% que sai dali é estreito demais e cobre 16,3% dos casos. Essa explicação do mecanismo está num documento de projeto, não no texto da dissertação; o texto traz os números e o limite de um dataset. *Âncora: cap. 6, seções 6.1 e 6.10; cap. 2, seção 2.2.*
### [Cuidado]
- Não diga "o TabFM é um professor ruim". Diga "o TabFM devolve um escalar na regressão; como professor distribucional é inviável, e como professor pontual repete o negativo".

## c9 · c9-curva · L1 · P
### [Tela]
Uma curva de quantis de τ = 0,05 a 0,95, com a faixa central de 80% destacada.
### [Fala]
Quantil é o valor abaixo do qual o alvo cai com uma probabilidade dada. Num exemplo inventado: o quantil 0,90 de uma entrega é 45 minutos; em nove de dez vezes ela chega até lá. O professor devolve 19 quantis por linha, de 5 a 95%, que dão o centro e a largura da incerteza. O rótulo real não traz isso. Para comparar curvas, preciso de um juiz.
### [Se perguntarem]
- **(A62)** Por que 19 quantis, de 0,05 a 0,95? **R:** A grade de 5 em 5% foi fixada no pré-registro. A dissertação não justifica o número 19. O que a grade garante é conter os níveis 0,10 e 0,90, que formam o intervalo de 80%. O que ela não vê são as caudas além de 5 e 95%. No relatório estendido, refazer com 99 níveis em quatro datasets não muda sinais nem ordenações. *Âncora: cap. 6, seção 6.1; cap. 2, seção 2.4; grade de 99 níveis no relatório estendido.*
- **(A81)** Que incerteza esses quantis representam: a do ruído dos dados ou a dúvida do modelo? **R:** A dissertação não usa essa classificação. O que o TabPFN devolve é uma aproximação da distribuição preditiva posterior, dado o contexto e o prior do pré-treino. Pela literatura, que aqui é contexto e não resultado meu, uma preditiva posterior mistura as duas coisas, e os 19 quantis não permitem separá-las. O que eu medi foi outra coisa: se a incerteza está calibrada. *Âncora: cap. 2, seções 2.2 e 2.4; a classificação aleatória e epistêmica não é discutida na dissertação.*
- **(N63)** O aluno de quantis substitui também o modelo pontual? **R:** Não. A previsão pontual dele é a mediana, e ela é pior em RMSE do que um XGBoost pontual treinado nos rótulos: em california, 0,276 contra 0,260, números recalculados dos artefatos. Quem precisa só de um número deve usar o modelo pontual, que ainda serve em poucos microssegundos. O aluno destilado é para quem precisa da distribuição. *Âncora: recalculado dos artefatos (`results/distillation/pareto.csv`); relatório estendido.*

## c9 · c9-fps · L1 · R
### [Tela]
"Mesma previsão pontual, garantias diferentes", no dataset fps_benchmark: previsão pontual de 107 a 109 FPS nas duas curvas; quantil 0,10, o piso da previsão, 108 contra 103 FPS. Aviso: ilustração tirada das curvas do professor.
### [Fala]
Um exemplo com dados reais, do dataset fps_benchmark, que mede quadros por segundo. Duas linhas têm quase a mesma previsão pontual, de 107 a 109. Mas o quantil 0,10, o piso que só falha em uma de dez vezes, é 108 numa e 103 na outra. Mesma média, garantias diferentes. Quem promete um mínimo precisa do piso, não da média. Aviso: a ilustração vem das curvas do professor, com linhas escolhidas para ficar legível; não é estatística do aluno. E como se ensina um quantil a um modelo?
### [Cuidado]
- Não diga "o aluno prevê 108 contra 103". Diga "é uma ilustração tirada das curvas do professor".

## c9 · c9-pinball · L1 · R
### [Tela]
A fórmula da perda pinball para τ = 0,9 e o gráfico em forma de V torto: errar para baixo custa 0,9; para cima, 0,1.
### [Fala]
A perda pinball é a função de erro que ensina um quantil. Ela cobra de forma assimétrica. No quantil 0,9, cada unidade de erro para baixo custa 0,9, e cada unidade para cima custa 0,1. Para pagar pouco, o modelo empurra a previsão para cima, até que só 10% dos casos fiquem acima dela. Esse ponto de equilíbrio é o quantil 0,9. Com outro nível, muda a assimetria e muda o quantil aprendido. É com essa perda que o controle aprende dos rótulos reais. A nota final junta todos os níveis.
### [Se perguntarem]
- **(F02)** O que é a perda pinball, na prática? **R:** Uma régua que cobra diferente conforme o lado do erro. No quantil 0,9, errar para baixo custa 0,9 por unidade e para cima 0,1. Num exemplo inventado, com alvo 50: prever 40 custa 9; prever 60 custa 1. Quem minimiza essa perda acerta o quantil 0,9. Na tese, o controle aprende os quantis por pinball nos rótulos reais; o aluno os recebe prontos do professor, por erro quadrático, então os braços diferem também na perda, e esse efeito não foi isolado. *Âncora: cap. 2, seção 2.4; contexto: Koenker e Bassett (1978).*
- **(A83)** A pinball e o CRPS têm relação? **R:** Têm. O CRPS que eu calculo é duas vezes a média da pinball nos 19 níveis. Então o controle é treinado diretamente na métrica do juiz, e o aluno destilado não, porque aprende por erro quadrático nas curvas do professor. Se há viés de métrica, ele favorece o controle; essa última frase é leitura minha, não está escrita na dissertação. *Âncora: cap. 2, seção 2.4.*

## c9 · c9-crps · L1 · P
### [Tela]
A fórmula do CRPS como integral do quadrado da distância entre a distribuição prevista F e o degrau no valor observado. Nota: se F colapsa num ponto, vira o erro absoluto.
### [Fala]
O juiz é o CRPS, sigla em inglês de escore contínuo de probabilidade ordenada. Ele mede a distância entre a distribuição prevista e o valor ocorrido; menor é melhor. Pune a curva larga demais e a estreita no lugar errado. Sai na unidade do alvo, por isso não comparo CRPS entre datasets e preciso de uma medida sem unidade: a retenção.
### [Se perguntarem]
- **(F03)** O que o CRPS mede, e o que não dá para fazer com ele? **R:** Mede a distância entre a curva acumulada prevista e o degrau do valor observado; menor é melhor. É uma regra de pontuação própria: ninguém ganha nota relatando uma distribuição em que não acredita. Se a previsão é um ponto, vira o erro absoluto. O que não dá: comparar CRPS entre datasets, porque sai na unidade do alvo, nem com outros trabalhos, porque o estimador pela grade de quantis tem viés que depende da grade. *Âncora: cap. 2, seção 2.4; contexto: Gneiting e Raftery (2007), Gneiting e Ranjan (2011).*
- **(A83)** O que é uma regra de pontuação própria, e por que importa aqui? **R:** É uma nota em que não se ganha mentindo: a melhor nota esperada vem de reportar a distribuição em que se acredita. O CRPS é própria. Isso importa porque ele decide quem é melhor, aluno ou controle. Uma nota só de cobertura seria manipulável: um intervalo absurdamente largo sempre cobre. No CRPS, largura demais e largura de menos são punidas. *Âncora: cap. 2, seções 2.1 e 2.4 (Gneiting e Raftery, 2007).*
- **(A82)** O CRPS em 19 níveis é uma aproximação. Isso afeta a comparação? **R:** Afeta os valores absolutos, não as comparações. A grade superestima o valor exato em cerca de 4 a 5%, quase igual para professor, aluno e controle, então o fator cancela nas razões. Com 99 níveis, em quatro datasets, sinais e ordenações não mudam. O que não se pode fazer é comparar o meu CRPS absoluto com o de outro artigo. *Âncora: cap. 2, seção 2.4 (viés que depende da grade); os 4 a 5% e a grade de 99 níveis estão no relatório estendido.*
- **(N49)** O CRPS já não mede calibração? Como o aluno tem CRPS melhor e cobertura pior? **R:** O CRPS premia calibração e nitidez juntas, numa nota só, média sobre todos os níveis. A cobertura do intervalo central olha uma coisa só. Dá para ganhar no total e perder nesse recorte. Em california, de alvo binarizado, o aluno tem CRPS 0,109 contra 0,180 do controle e cobre 59% contra 88%: intervalos bem posicionados, mas estreitos demais. Por isso reporto os dois. *Âncora: cap. 2, seção 2.4; números recalculados dos artefatos (`results/distillation/distill.csv`).*
### [Cuidado]
- Não diga "o CRPS do dataset A é menor que o do B, logo o aluno vai melhor em A". Diga "o CRPS sai na unidade de cada alvo; só comparo sistemas dentro do mesmo dataset".

## c9 · c9-r-cobertura · L1 · R · NOVA
### [Tela]
"Cobertura: o intervalo cumpre o que promete?": intervalo central de 80% = do quantil 0,10 ao 0,90 · cobertura (PICP) = fração das linhas em que o valor real cai dentro · ilustração: 650 de 1.000 = 65%, confiante demais · muito acima de 80%: modesto demais · cobrir não basta: lê-se junto com a largura · H2 pedia 75 a 85%: o aluno fica na faixa em só 10 de 20.
### [Fala]
Cobertura é contar. O intervalo central de 80% vai do quantil 0,10 ao 0,90. Num exemplo inventado: em mil linhas de teste, o valor real cai dentro em 650. Cobertura de 65%: o modelo é confiante demais, os intervalos são estreitos. Se caísse em 950, seria modesto demais. Cobrir não basta, porque um intervalo enorme sempre cobre: olha-se também a largura. A H2 pedia de 75 a 85%, e o aluno fica nessa faixa em só 10 de 20.
### [Se perguntarem]
- **(F04)** O que é PICP? **R:** Sigla em inglês de probabilidade de cobertura do intervalo de predição: a fração dos casos de teste em que o valor real cai dentro do intervalo nominal. Muito abaixo do nominal indica um modelo superconfiante; muito acima, subconfiante. *Âncora: cap. 2, seção 2.4.*
- **(F01)** O que é um quantil, na prática? **R:** O valor que o alvo não ultrapassa numa dada fração dos casos. Num exemplo inventado de entrega: quantil 0,5 de 30 minutos, metade chega antes; quantil 0,9 de 45 minutos, nove em dez chegam até lá. O professor dá 19 quantis por linha, de 0,05 a 0,95. *Âncora: cap. 2, seção 2.4; cap. 6, seção 6.1.*
- **(F04)** Se a cobertura fica fora da faixa em 10 de 20, o que sobra da destilação? **R:** Sobra o resultado de CRPS, 16 de 20, que é o que eu afirmo, e com tamanho modesto. A cláusula de cobertura da H2 não se cumpre e eu digo isso: o aluno herda parte da forma da distribuição, não a cobertura. Um passo de calibração no estilo conformal só foi testado em piloto de 5 datasets. *Âncora: cap. 6, seções 6.2, 6.4 e 6.6.*
### [Cuidado]
- Não diga "o aluno herda a incerteza do professor". Diga "herda parte da forma; a cobertura fica fora da faixa em 10 de 20".

## c9 · c9-perdas · L1 · R
### [Tela]
Duas fórmulas lado a lado. Controle: média da pinball entre o rótulo real e o quantil previsto. Aluno: média do erro quadrático entre o quantil previsto e o quantil do professor. Legenda: o controle descobre o quantil; o aluno o recebe pronto.
### [Fala]
As duas fórmulas mostram a diferença entre os braços. O controle tem um único valor observado por linha e precisa descobrir cada quantil; a perda que faz isso é a pinball. O aluno recebe o quantil pronto do professor, um número por linha e por nível. Para ele é uma regressão comum, por erro quadrático. O alvo muda e, com ele, a perda. O efeito da perda sozinha não foi isolado; é uma limitação declarada. O que fiz foi re-sintonizar os dois braços, como mostro adiante. Antes, como o professor rotula.
### [Se perguntarem]
- **(A63)** Por que não usar a mesma perda nos dois braços? **R:** Porque cada braço tem um problema diferente. Sobre o rótulo real, o erro quadrático estimaria a média, não um quantil; então o controle precisa da pinball. Sobre o quantil pronto do professor, o que se quer é reproduzir aquele número, e isso é erro quadrático. Esse raciocínio é meu; o texto diz que os braços diferem no alvo e na perda e que o efeito da perda não foi isolado. *Âncora: cap. 2, seção 2.4; cap. 6, seções 6.4 e 6.10.*
- **(N50)** Vocês testaram dar ao aluno a mesma perda do controle? **R:** Num piloto, sim, e ele está no relatório estendido. Sorteei oito pseudo-rótulos por linha da distribuição do professor e treinei o aluno com a pinball. A hipótese de que isso igualaria ou superaria o aluno por erro quadrático foi refutada: só ganhou em california, e custou de cerca de 3 a 44 vezes o tempo de treino. É um piloto de cinco datasets; não fecha a questão da perda. *Âncora: relatório estendido (apêndice de análises suplementares).*

## c9 · c9-oof · L1 · R
### [Tela]
Esquema de dobras: dobra 1, dobra 2, até a dobra k. A dobra que está fora do contexto recebe os rótulos. Título: rotulagem fora da dobra (OOF).
### [Fala]
OOF é a sigla em inglês de fora da dobra. Divido o pool em cinco fatias. Cada fatia é rotulada por um professor que teve as outras quatro como contexto, e nunca a própria. O motivo: se a linha está no contexto, o professor já viu a resposta e devolve uma previsão colada no rótulo e confiante demais. O aluno herdaria essa confiança falsa. O cuidado vem do Pocket FM, em classificação. Na próxima tela, o que acontece sem ele.
### [Se perguntarem]
- **(A65)** Quantas dobras? **R:** Cinco. O número está no código, no pré-registro e no cap. 6, seção 6.1. *Âncora: cap. 6, seção 6.6; cap. 2, seção 2.5; `scripts/distill.py`.*
- **(N51)** O professor que rotula é o mesmo que serve de referência na retenção? **R:** É o mesmo modelo, com contextos diferentes. Para rotular, cada professor vê quatro quintos do pool. Para a referência no teste, vê o pool inteiro, até o teto de 50 mil linhas. Minha leitura é que isso joga contra o aluno, não a favor, e o relatório estendido mostra que o tamanho do contexto contribui pouco. *Âncora: `scripts/distill.py`; relatório estendido.*
- **(A64)** E o contexto do professor na rotulagem? **R:** Quatro quintos do pool, com teto de 50 mil linhas e 8 membros de ensemble. Entre os cinco datasets centrais, só o year_prediction passa do teto e é subamostrado. *Âncora: cap. 6, seção 6.1; `scripts/distill.py`.*

## c9 · c9-oofp · L1 · R
### [Tela]
"O que o OOF protege": com vazamento, o CRPS quase não muda (no máximo cerca de 0,003 em três de quatro datasets); com OOF, a cobertura fica de 0,5 a 5,1 p.p. mais perto do nominal. Protege a calibração, não a acurácia.
### [Fala]
Refiz a rotulagem sem a proteção, com o mesmo tamanho de contexto, em quatro datasets. Isso é uma ablação: repetir o experimento sem uma peça para ver o que ela faz. O desempenho preditivo quase não muda: o CRPS varia no máximo 0,003 em três dos quatro. O que piora é a cobertura: os intervalos do aluno ficam estreitos demais. Com o OOF, ela fica de 0,5 a 5,1 pontos percentuais mais perto do nominal. Em regressão, a rotulagem fora da dobra protege a calibração, não o desempenho preditivo. Volto à medida do resultado.
### [Se perguntarem]
- **(A65)** Por que o vazamento quase não mexe no CRPS, mas piora a cobertura? **R:** O texto afirma o resultado e o mecanismo: o professor fica confiante demais nas linhas que tem no contexto, e essa confiança passa ao aluno como intervalos estreitos. A minha leitura do porquê o CRPS não se move é que dois efeitos se cancelam: o centro da curva fica mais perto do rótulo, o que ajuda, e a largura encolhe demais, o que atrapalha. A cobertura só enxerga o segundo. Essa decomposição é inferência minha. *Âncora: cap. 6, seção 6.6.*
### [Cuidado]
- Não diga "sem OOF o aluno piora". Diga "sem OOF a acurácia quase não muda; o que piora é a cobertura, em quatro datasets".

## c9 · c9-ret · L1 · P
### [Tela]
Três barras de CRPS no dataset cpu_activity, em que menor é melhor: controle 1,294, aluno 1,178, professor 1,061. Retenção: +0,500.
### [Fala]
Retenção é a fração da vantagem do professor sobre o controle que o aluno preserva. Zero: não ganhou nada. Um: alcançou o professor. Negativa: destilar piorou. No cpu_activity, o controle tem CRPS 1,294, o professor 1,061 e o aluno 1,178: retenção de 0,50. Como é uma divisão, fica instável quando o professor quase empata com o controle; por isso conto sinais e uso a mediana. Aos resultados.
### [Se perguntarem]
- **(A66)** Por que a retenção é instável, e por que contagem e mediana em vez da média? **R:** Porque é uma divisão, e embaixo está a vantagem do professor sobre o controle. Quando essa vantagem é quase zero, qualquer diferença pequena em cima vira um número enorme. No pumadyn32nh a retenção sai acima de 1; no fifa, uma perda de 1,9% de CRPS vira retenção de −1,29. Uma média seria dominada por esses casos. Por isso as conclusões usam o sinal, 16 de 20, e a mediana. *Âncora: cap. 6, seções 6.1 e 6.4 (tabela por dataset); a justificativa explícita está no relatório estendido.*
- **(N51)** O professor do denominador é o mesmo que rotulou? **R:** É o mesmo modelo, com o pool inteiro como contexto, até 50 mil linhas; na rotulagem cada professor viu quatro quintos. O efeito é pequeno e, na minha leitura, desfavorável ao aluno. *Âncora: `scripts/distill.py`; relatório estendido.*
### [Cuidado]
- Não diga "o aluno retém 50% do professor". Diga "neste dataset, 50%; na mediana dos 20, de 12 a 19%, com a cobertura fora da faixa em 10 de 20".

## c9 · c9-neg · L1 · P
### [Tela]
"Primeiro resultado: a média não se transfere." O aluno pontual vence o controle em 4 de 20; H1 refutada (0 de 5 no critério registrado); resultado negativo.
### [Fala]
O primeiro resultado é negativo. Ensinei ao aluno só a média do professor e medi por RMSE, a raiz do erro quadrático médio. O aluno pontual vence o controle em só 4 de 20, e nenhum dos 5 centrais retém metade da vantagem: H1 refutada. Com dados de tamanho realista, a média do professor nada acrescenta ao que o aluno tira dos rótulos. E a curva inteira?
### [Se perguntarem]
- **(N52)** A retenção de RMSE da H1 foi medida contra qual referência? O pré-registro falava no melhor GBDT ajustado. **R:** Houve uma correção de processo, registrada. No começo eu ancorava a retenção pontual no XGBoost do benchmark. Uma auditoria de código, em 24 de julho, mostrou que isso inflava a retenção em cerca de duas vezes, porque aquele modelo usa outro pool e outro pré-processamento. Passei a ancorar no controle pontual do próprio pipeline. Com a âncora correta, a refutação fica mais forte: nenhum dos cinco chega a 50%. *Âncora: cap. 6, seção 6.3; `scripts/distill.py` e histórico de commits (a versão curta só dá o veredito).*
- **(A79)** O professor não era fraco demais? **R:** Testei essa objeção com o TabFM como professor pontual, nos cinco datasets centrais, e o negativo se mantém nos cinco: nenhuma célula chega aos 50% de retenção da H1. Em california, as duas células destiladas superam o controle, com retenção de no máximo 0,11. Em california, a vantagem de referência do TabFM é quase seis vezes a do TabPFN, e mesmo assim destilar a média não ajuda. O limite: esse fator foi medido num único dataset, de alvo binarizado. *Âncora: cap. 6, seção 6.3.*
- **(A80)** Mas há trabalho recente que relata ganho pontual em regressão. **R:** Sim, Jeong e coautores, de outubro de 2026, posterior aos experimentos principais da destilação, de julho de 2026, com professores mais novos e outra receita. O meu negativo vale para o meu protocolo. Tenho uma hipótese que torna os dois compatíveis, o ganho pontual seria de poucos dados, mas não rodei a receita deles. Está na tela de reserva. *Âncora: cap. 2, seção 2.7; cap. 6, seção 6.3.*
### [Cuidado]
- Não diga "o XGBoost aprende sozinho tudo o que o professor sabe sobre a média". O professor continua à frente em RMSE. Diga "a média do professor não acrescenta ao aluno nada além do que ele tira dos rótulos".

## c9 · c9-tabfm · L1 · R
### [Tela]
"E com um professor quase 6× mais forte?" Replicação com o TabFM como professor pontual. Vantagem de referência em california (alvo binarizado): 0,028 contra 0,005 de RMSE. Só as duas células destiladas de california superam o controle, com melhor retenção de 0,11; as outras oito ficam no nível do controle ou abaixo.
### [Fala]
A objeção natural ao negativo é: o professor era fraco. Testei. Repeti o experimento pontual com o TabFM como professor, nos 5 datasets centrais. Em california, a vantagem dele sobre o controle é quase seis vezes a do TabPFN: 0,028 contra 0,005 de RMSE. Mesmo assim, das dez células destiladas, só as duas de california passam o controle, com retenção de no máximo 0,11. O negativo não se explica por professor fraco. O limite: esse fator de seis foi medido num dataset só, de alvo binarizado.
### [Se perguntarem]
- **(A79)** O que são essas dez células, e o que é a vantagem de referência? **R:** São 5 datasets vezes duas variantes de alvo de destilação. A vantagem de referência é o denominador da retenção: o RMSE do controle pontual menos o do professor. O que isso mostra é que a refutação da H1 não depende de o professor ser fraco. O que não mostra é que o XGBoost alcança o professor: o professor continua à frente em RMSE. *Âncora: cap. 6, seção 6.3; detalhe das células no relatório estendido.*
### [Cuidado]
- Não diga "o TabFM é seis vezes mais forte". Diga "a vantagem de referência do TabFM é quase seis vezes a do TabPFN, medida só em california, de alvo binarizado".

## c9 · c9-pool · L1 · R
### [Tela]
"O resquício pontual é um fenômeno de poucos dados": varredura de pool com 800, 2.000 e 8.000 linhas. wine_quality: +0,026 com 800, desaparece a partir de 2.000. california (alvo binarizado): resíduo marginal de +0,005 com 2.000, ausente com 8.000. Jeong et al. (2026): ganho pontual com TabPFN v3 e TabICLv2, sob outra receita. As duas leituras são compatíveis; a reconciliação é proposta, não demonstrada.
### [Fala]
Sobra um resquício de ganho pontual, e ele é de poucos dados. Limitei o pool a 800, 2 mil e 8 mil linhas. Em wine_quality há ganho de 0,026 com 800 linhas, que some a partir de 2 mil. Isso importa por causa de Jeong e coautores, de outubro de 2026, que relatam ganho pontual em regressão com professores mais novos e outra receita. Os dois resultados podem ser verdadeiros ao mesmo tempo. Mas eu não rodei a receita deles: a reconciliação é uma proposta, não uma demonstração.
### [Se perguntarem]
- **(A80)** Qual é a receita diferente de Jeong et al.? E por que "compatível" e não "reconciliado"? **R:** Eles destilam só a previsão pontual, avaliam só por RMSE, e a receita difere em três pontos que não repliquei: rotulam com o contexto completo, ampliam o conjunto com consultas sintéticas, e o aluno treina só com predições do professor. Compatível quer dizer que os dois resultados podem ser verdadeiros ao mesmo tempo. Reconciliado exigiria rodar a receita deles no meu protocolo, e isso não foi feito. O que digo sobre o artigo é o que a dissertação e o registro datado afirmam. *Âncora: cap. 2, seção 2.7; cap. 6, seção 6.3.*

## c9 · c9-pos · L1 · P
### [Tela]
"Segundo resultado: a forma se transfere, em parte." Em destaque: 16 de 20, p ≈ 0,019 sob a correção sequencial.
### [Fala]
Ensinando a curva de quantis, o aluno vence o controle em CRPS em 16 dos 20 datasets. O teste de sinal diz se isso é acaso: só conta vitórias, como cara ou coroa. O p é cerca de 0,019, já com uma correção que explico a seguir. Mostra que o aluno vence mais do que o acaso explica, não por quanto. A forma se transfere, em parte, e o tamanho é pequeno.
### [Se perguntarem]
- **(A67)** Por que teste de sinal e não um teste t? **R:** O teste de sinal só pergunta em quantos datasets o aluno ganhou, e não supõe nada sobre a distribuição das diferenças. Isso importa porque a retenção tem valores extremos, de −1,29 a +1,06, e as diferenças brutas de CRPS estão em unidades diferentes por dataset. A dissertação não discute o teste t; essa justificativa é leitura minha. O Wilcoxon, que usa as magnitudes por postos, entra como suplementar. *Âncora: cap. 6, seções 6.2 e 6.4.*
- **(A70)** Qual número o senhor cita primeiro? **R:** O placar, que é o resultado confirmatório: 16 de 20, p de cerca de 0,019 com a correção sequencial. Logo em seguida, a magnitude como faixa: de 1,4 a 2,8% de ganho mediano de CRPS, que corresponde a reter de 12 a 19% da vantagem do professor, com a ponta de baixo como estimativa conservadora. Depois, a cobertura, que fica fora da faixa em 10 de 20. *Âncora: cap. 6, seção 6.4.*
- **(N53)** O que as três sementes variam? **R:** Só o treino do aluno e do controle. O professor é determinístico dada a semente, e a partição de treino e teste é uma só, a do benchmark. Refiz com dez sementes nos 20 datasets: o placar continua 16 de 20 e a mediana, 0,19. O que não foi variado, na população principal, é a partição. *Âncora: cap. 6, seção 6.4 (tabela de robustez); detalhe no relatório estendido.*
- **(N54)** O aluno vence o controle. Ele chega perto do professor? **R:** Não. No confronto direto de CRPS, o professor vence o aluno em 19 dos 20 datasets; esse número é recalculado dos artefatos. O tamanho real está na retenção: de 12 a 19% da vantagem do professor, na mediana, com a cobertura fora da faixa em 10 de 20. *Âncora: recalculado dos artefatos (`results/distillation/winrate_by_tier.csv`); cap. 6, seção 6.4.*
### [Cuidado]
- Não diga "p de 0,006". Diga "p de cerca de 0,019, com a correção sequencial; 0,006 é o valor sem a correção".
- Não diga "a distribuição se transfere". Diga "a forma se transfere, em parte".

## c9 · c9-seq · L1 · P
### [Tela]
Linha do tempo: pré-registro (5 datasets), leitura interina (15), final (20). O p vai de 0,006 a 0,0189. Detalhes: interina com 15, 11 positivos, p = 0,059; erro global 0,0283; níveis atingíveis 0,0176 e 0,0207; 5 de 5 nos datasets acrescentados (p = 0,03125).
### [Fala]
Houve uma leitura no meio: com 15 datasets havia 11 vitórias, p de 0,059. Depois completei os 20. Olhar duas vezes dá duas chances de acertar por sorte. A correção trata isso como um desenho sequencial, de dois estágios, e o p sobe de 0,006 para 0,0189. Continua abaixo de 5%, e é esse que sustento. Agora, o tamanho.
### [Se perguntarem]
- **(A67)** O que é o desenho sequencial de dois estágios, e o que são os níveis atingíveis? **R:** São duas leituras, cada uma a 5% nominais: uma com 15 datasets, outra com 20. Como o teste conta vitórias, o p só assume certos valores. No primeiro estágio eu rejeitaria com 12 ou mais vitórias em 15, chance de 0,0176 por acaso; no segundo, com 15 ou mais em 20, chance de 0,0207. O erro global das duas leituras juntas é 0,0283, abaixo de 5%. A conta do 0,0189 está na tela de reserva seguinte. *Âncora: cap. 6, seção 6.2; `scripts/interim_sequencial.py`.*
- **(A67)** A regra de parada estava escrita antes da leitura do meio? **R:** Não. O desenho de dois estágios é uma reconstrução posterior, feita depois de uma auditoria. O que sustento é isto: mesmo tratando a leitura do meio como uma chance extra de rejeitar, o p fica abaixo de 5%. Escolhi o ajuste que respeita a ordem das leituras, que é o mais conservador; um Bonferroni com duas leituras daria um p menor, 0,012. *Âncora: cap. 6, seção 6.2; adendo do pré-registro.*
### [Cuidado]
- Não diga "o desenho sequencial foi planejado". Diga "a leitura do meio foi declarada e corrigida depois, de forma conservadora".

## c9 · c9-r-seq · L1 · R · NOVA
### [Tela]
Título "A conta do p sequencial: 0,0189". Estágio 1 (15 datasets): rejeitaria com 12 ou mais positivos; chance sob H0: 0,0176. Vieram 11: não rejeita; segue para os 5 restantes. Chegar a 16 de 20 assim exige 11 e depois 5 em 5: 0,0013. Soma: 0,0176 + 0,0013 = 0,0189; sem a correção seria 0,006.
### [Fala]
A conta, passo a passo. Sem professor útil, cada dataset seria cara ou coroa. No primeiro estágio, com 15 datasets, eu rejeitaria com 12 ou mais vitórias; a chance disso por acaso é 0,0176. Vieram 11, então não rejeitei e segui para os 5 restantes. Chegar a 16 de 20 por esse caminho exige 11 em 15 e depois 5 em 5: chance de 0,0013. Somando as duas maneiras de obter algo tão extremo, 0,0176 mais 0,0013, dá 0,0189. Sem a correção seria 0,006. Olhar no meio tem preço, e o p paga.
### [Se perguntarem]
- **(A67)** De onde saem 0,0176 e 0,0013? **R:** Da binomial com moeda justa. Doze ou mais caras em 15 lances: 576 casos em 32.768, que dá 0,0176. Exatamente 11 em 15, e depois 5 em 5: 1.365 em 32.768, vezes 1 em 32, que dá 0,0013. Foi exatamente o caminho observado: 11 em 15, depois 5 em 5. Os valores estão na dissertação; a decomposição foi refeita com o script do repositório. *Âncora: cap. 6, seção 6.2; `scripts/interim_sequencial.py`.*
- **(A67)** E só os cinco datasets novos, isolados? **R:** Cinco vitórias em cinco, p de 1 em 32, isto é, 0,03125. É uma leitura à parte, que não depende da leitura do meio. *Âncora: cap. 6, seção 6.2.*

## c9 · c9-r-p019 · L1 · R · NOVA
### [Tela]
"O que o p ≈ 0,019 diz e o que não diz": diz: o aluno vence o controle em CRPS com mais frequência que o acaso (16 de 20) · não diz por quanto (retenção de 12 a 19%; CRPS de 1,4 a 2,8%) · não diz que a incerteza é confiável (cobertura fora da faixa em 10 de 20) · não diz que vence quem dispensa o professor (12 de 20, p = 0,25) · não diz que vale fora destes 20 datasets.
### [Fala]
O p de cerca de 0,019 sustenta uma coisa: o aluno vence o controle com mais frequência do que o acaso explicaria. Não diz por quanto: a retenção mediana é de 12 a 19%. Não diz que a incerteza do aluno é confiável: a cobertura falha em 10 de 20. Não diz que ele vence quem dispensa o professor, nem que vale fora destes datasets. É um avanço medido e modesto, não uma virada.
### [Se perguntarem]
- **(F15)** Por que o teste de sinal, e não o Wilcoxon, como confirmatório? **R:** Porque as retenções estão em escalas que não se comparam entre datasets, e o teste de sinal só conta o lado de cada diferença: é exato e robusto à escala. O Wilcoxon entra como suplementar, com p = 0,045 unilateral. *Âncora: cap. 2, seção 2.5; cap. 6, seção 6.4.*
- **(F15)** Por que 0,019 e não 0,006? **R:** Porque houve uma leitura intermediária com 15 datasets. Tratado como desenho de dois estágios, o p ajustado pela ordem dos estágios é 0,0189; o 0,006 é o de um estágio só, que eu não uso como confirmatório. *Âncora: cap. 6, seção 6.2.*
### [Cuidado]
- Não diga "a destilação resolve o custo do foundation model". Diga "um avanço medido e modesto: 16 de 20, retenção de 12 a 19%, cobertura fora da faixa em 10 de 20".

## c9 · c9-sens · L1 · R
### [Tela]
"Sensibilidade à escolha de datasets": com os quatro omitidos, 17/24, p = 0,032; sem os dois sobrepostos, 16/22, p = 0,026.
### [Fala]
E se eu tivesse escolhido outros datasets? A regra de tamanho alcançava 19 datasets da suíte CTR23, e eu rodei 15. Os quatro omitidos foram medidos depois, no mesmo protocolo. Com eles, o placar é 17 de 24, p de 0,032. Tirando os dois que se sobrepõem a datasets do meu núcleo, 16 de 22, p de 0,026. O veredito não depende da escolha. Um dos quatro ficou de fora sem justificativa registrada, e eu digo isso.
### [Se perguntarem]
- **(A60)** Quais são os quatro omitidos, e o que aconteceu neles? **R:** Os nomes estão no relatório estendido: white_wine, o california contínuo, superconductivity e naval_propulsion_plant, este último sem justificativa registrada. O aluno vence no california contínuo e perde nos outros três; duas dessas derrotas pelo mesmo mecanismo de duplicatas do wine_quality. Foram medidos em cinco partições, com a regra de relato fixada antes. *Âncora: cap. 6, seções 6.1 e 6.4 (tabela de robustez); relatório estendido.*
### [Cuidado]
- Não diga "a população foi fixada antes de qualquer resultado". Diga "a regra de tamanho foi fixada na leitura do meio; os quatro omitidos foram medidos e o veredito não muda".

## c9 · c9-friedman · L1 · R
### [Tela]
"Cinco sistemas distribucionais, um teste global": Friedman com χ² = 64,6 sobre professor, destilado, controle, QRF e NGBoost; ranks médios 1,1, 2,3, 3,1, 3,6 e 4,9. Nemenyi (CD = 1,36): o destilado é o único que não se separa do professor (não separar não é empatar: no confronto direto o professor vence em 19 de 20). Bootstrap reamostrando os 20 datasets: IC95 da retenção mediana [0,08; 0,44] (relatório estendido).
### [Fala]
Aqui comparo cinco sistemas de uma vez: professor, aluno destilado, controle, QRF e NGBoost. O teste de Friedman pergunta se os ranks médios diferem, e rejeita com folga. O Nemenyi, que compara todos os pares, só separa sistemas com mais de 1,36 de diferença de rank. O aluno é o único que ele não separa do professor. Atenção: não separar não é empatar. No confronto direto, o professor vence o aluno em 19 de 20. Aluno e controle também ficam abaixo desse limiar, por isso esse par é julgado pelo teste pareado. Isto está no relatório estendido.
### [Se perguntarem]
- **(A69)** Por que o par aluno contra controle é julgado pelo teste pareado, e não pelo Nemenyi? **R:** O Nemenyi compara os dez pares possíveis e paga por todos: só separa diferenças de rank acima de 1,36, e aluno e controle diferem em 0,8. Mas essa é a comparação que o desenho definiu de antemão, um par específico. Para um par planejado, o teste pareado tem mais poder; aqui é o teste de sinal, 16 em 20. *Âncora: relatório estendido; recalculado dos artefatos (`results/distillation/friedman_systems.csv`).*
- **(N54)** O Nemenyi não separa o aluno do professor. Então o aluno é tão bom quanto o professor? **R:** Não. O professor tem CRPS melhor que o aluno em 19 dos 20 datasets; a exceção é o pumadyn32nh, por uma margem mínima. O Nemenyi não os separa porque é um teste fraco com cinco sistemas e vinte datasets. O aluno é melhor que o controle com frequência; do professor ele continua longe. *Âncora: recalculado dos artefatos; relatório estendido.*
- **(A68)** O intervalo de 0,08 a 0,44 da retenção mediana é um bootstrap de quê? **R:** Dos datasets. Tenho 20 retenções, uma por dataset; sorteio 20 com reposição, calculo a mediana e repito 10 mil vezes. O intervalo fica todo acima de zero, então a mediana positiva não depende de um ou dois datasets. É diferente do outro bootstrap, que reamostra as linhas de teste dentro de cada dataset. Este número está no relatório estendido, não na versão curta. *Âncora: relatório estendido; `results/distillation/bootstrap_retention.csv`.*
### [Cuidado]
- Não diga "o aluno empata com o professor". Diga "o Nemenyi não os separa, mas no confronto direto o professor vence em 19 de 20".

## c9 · c9-floresta · L1 · R
### [Tela]
Gráfico de floresta, dataset a dataset, com intervalos: 12 vitórias claras, 1 na margem, 3 empates positivos, 1 empate negativo, 3 derrotas claras.
### [Fala]
Esta figura mostra cada dataset com o seu intervalo de confiança, obtido reamostrando as linhas de teste. A contagem é: 12 vitórias claras, 1 na margem, 3 empates com estimativa positiva, 1 empate com estimativa negativa e 3 derrotas claras. O teste de sinal conta uma vitória mínima como vitória. Aqui se vê quais são firmes. O ganho de 0,1% em cps88wages, por exemplo, é indistinguível de zero. Por isso o placar nunca vai sozinho: vem com a magnitude, que é a próxima tela.
### [Se perguntarem]
- **(A68)** Esses intervalos são do mesmo bootstrap da retenção mediana? **R:** Não. Aqui a reamostragem é das linhas do teste, dentro de cada dataset, com modelo e partição fixos; diz se cada vitória individual se distingue de ruído de amostragem. O outro reamostra os 20 datasets e fala da mediana entre datasets. *Âncora: cap. 6, seção 6.4 (tabela e figura por dataset).*
### [Cuidado]
- Não diga "16 vitórias". Diga "16 retenções positivas, das quais 12 são vitórias claras pelo intervalo".

## c9 · c9-mag · L1 · P
### [Tela]
"O placar é robusto. A magnitude é pequena." Retenção mediana 0,19 → 0,12 com a re-sintonia; ganho mediano de CRPS 2,8% → 1,4%; placar 16/20 inalterado (15/19 sem o dataset binarizado, p = 0,010); retenção média re-sintonizada −0,02.
### [Fala]
O placar é firme; o efeito é pequeno. Os hiperparâmetros herdados tinham sido buscados para a perda do aluno, não para a do controle. Na re-sintonia, refiz a busca em separado para cada braço: o placar ficou em 16 de 20, e a magnitude caiu pela metade. Afirmo a faixa: retenção mediana de 12 a 19% e ganho mediano de CRPS de 1,4 a 2,8%, e a de baixo é a conservadora. E a cobertura do aluno fica fora da faixa em 10 de 20.
### [Se perguntarem]
- **(A70)** A re-sintonia cortou a magnitude pela metade. Qual número vale? **R:** A faixa inteira, com a ponta de baixo como estimativa conservadora: ganho mediano de CRPS de 1,4 a 2,8%, retenção de 12 a 19%. Nunca cito o 2,8% ou o 0,19 sozinhos. A hipótese registrada da re-sintonia era que os hiperparâmetros herdados fossem um piso da retenção; ela foi refutada, e a magnitude foi revista para baixo pelo próprio trabalho. *Âncora: cap. 6, seções 6.2, 6.4 e 6.10.*
- **(A70)** A mediana é positiva e a média é negativa. Como? **R:** A retenção é uma divisão e dispara quando o professor quase empata com o controle. As poucas derrotas têm retenções muito negativas e puxam a média para menos 0,02. A mediana e o placar não dependem desses extremos. Eu reporto a média justamente para não escondê-la. *Âncora: cap. 6, seções 6.4 e 6.10.*
- **(G19)** Então o resultado é pequeno. Por que ele importa? **R:** Porque é medido contra um controle idêntico, registrado antes, e sobrevive à re-sintonia, à troca de sementes e à troca de datasets. É a primeira evidência, até onde alcançam as minhas buscas datadas, de que parte da forma da distribuição passa para um aluno de árvores. Pequeno e bem delimitado é o que eu sustento. *Âncora: cap. 6, seções 6.4 e 6.10; cap. 2, seção 2.8.*
### [Cuidado]
- Não diga "o aluno retém 19% do professor". Diga "de 12 a 19% na mediana, a ponta de baixo é a conservadora, e a cobertura fica fora da faixa em 10 de 20".
- Não cite a retenção de um dataset isolado como resultado, nem o ganho de california, que tem alvo binarizado.

## c9 · c9-suple · L1 · R
### [Tela]
"Instrumentos suplementares, menos convictos": Wilcoxon unilateral p = 0,045 (o bilateral, 0,090, não rejeitaria); numa família que os inclua, o p ajustado do principal seria 0,057.
### [Fala]
Dois instrumentos suplementares concordam com o resultado, com menos firmeza. O Wilcoxon, que usa também o tamanho das diferenças, dá p de 0,045 na versão unilateral; a bilateral, 0,090, não rejeitaria. Sem o dataset de alvo binarizado, o unilateral vai a 0,067. E se eu pusesse esses instrumentos na mesma família de testes do principal, o p ajustado do principal seria 0,057. O resultado confirmatório é um só, o teste de sinal com a correção sequencial. Os outros são apoio, e apoio fraco.
### [Se perguntarem]
- **(A67)** Por que o Wilcoxon é menos firme que o teste de sinal aqui? **R:** Porque ele usa as magnitudes, e as poucas derrotas têm retenções grandes em módulo, que pesam nos postos. O teste de sinal só conta vitórias. Os dois apontam na mesma direção; a firmeza é diferente, e eu mostro os dois. *Âncora: cap. 6, seções 6.4 e 6.10.*

## c9 · c9-naodeu · L1 · P
### [Tela]
"O que não deu certo": cobertura dentro de ±5 p.p. em só 10 de 20 (H2 não confirmada como conjunção); H3 não confirmada como registrada; fifa e diamonds_real: falhas sem explicação.
### [Fala]
O que não deu certo tem o mesmo destaque. O intervalo de 80% vai do quantil 0,10 ao 0,90, e o critério aceitava cobertura de 75 a 85%. O aluno fica nela em só 10 dos 20 datasets. A H2 pedia CRPS melhor e cobertura na faixa, juntos; só a primeira vale, e ela não se confirma. A H3 também não, e duas derrotas seguem sem explicação.
### [Se perguntarem]
- **(A71)** Por que a H2 cai "como conjunção"? E para que lado o aluno erra? **R:** Uma hipótese "A e B" só se confirma se as duas valem. A cláusula de CRPS vale em 16 de 20; a de cobertura, em 10 de 20, e 2 dos 5 centrais. Eu separo as cláusulas em vez de reescrever a hipótese depois do fato. Recontando dos artefatos, o aluno cobre de menos em 9 dos 10 em que falha: intervalos estreitos demais. *Âncora: cap. 6, seção 6.4; cap. 2, seção 2.4; a direção do erro é recalculada dos artefatos.*
- **(N56)** Se um passo conformal conserta a cobertura, por que a H2 não é dada como confirmada? **R:** Porque a hipótese registrada era sobre o aluno destilado puro, e eu não mudo a hipótese depois de ver o resultado. O passo de calibração foi um reparo testado depois, num piloto de 5 datasets declarado como piloto. Um piloto não confirma uma hipótese registrada em 20. *Âncora: cap. 6, seções 6.2, 6.6 e 6.10.*
- **(N49)** Como o aluno tem CRPS melhor e cobertura pior? **R:** O CRPS é uma nota só, média sobre todos os níveis, que junta posição e largura. A cobertura olha só a frequência entre dois quantis. O aluno posiciona bem as curvas e as faz estreitas demais: ganha no total e perde nesse recorte. *Âncora: cap. 2, seção 2.4.*
- **(N55)** O 10 de 20 é do intervalo de 80 ou de 90%? **R:** De 80%. A H2 pede os dois níveis; o de 90% foi medido só nos cinco centrais, 2 de 5 na faixa, e nos 20 não, o que é uma limitação. *Âncora: cap. 6, seção 6.4; pré-registro.*
### [Cuidado]
- Não diga "o aluno é calibrado" nem "a cobertura se resolve com calibração conformal". Diga "a cobertura fica na faixa em 10 de 20; um passo de calibração no estilo conformal a aproximou do nominal num piloto de 5 datasets".

## c9 · c9-derrotas · L1 · R
### [Tela]
"Diagnóstico das derrotas": wine_quality, 27,6% do teste com gêmeo exato no pool; health_insurance, −0,26 → +0,65 com re-sintonia; fifa, sem explicação, hipótese do log refutada (−1,29 → −1,69); diamonds_real, sem explicação.
### [Fala]
Investiguei cada derrota. Em wine_quality, 27,6% das linhas de teste têm um gêmeo exato no pool: o controle memoriza, o aluno não. No dataset sem duplicatas, a derrota some. Em health_insurance, a retenção vai de −0,26 para +0,65 com a re-sintonia: era configuração. Em fifa e diamonds_real, não achei explicação. Testei a hipótese de que um logaritmo no alvo resolveria, e ela foi refutada: fifa piora, de −1,29 para −1,69. Duas falhas ficam sem causa conhecida, e eu as deixo assim.
### [Se perguntarem]
- **(N57)** As duplicatas explicam o wine_quality. Elas não afetam outros datasets? **R:** Afetam. Gêmeo é uma linha de teste cujos atributos aparecem idênticos no pool. Recalculando dos artefatos: no sarcos são 14,6% das linhas, e ali o aluno perde nos gêmeos mas ganha tanto no resto que o saldo é positivo; no cps88wages são quase 88%, e o resultado é um empate. É o mesmo cps88wages que o cap. 6 usa para mostrar que a retenção de 0,47 vem de um ganho de 0,1%. A dissertação faz o diagnóstico só para o wine_quality e para os omitidos; dizer que o mecanismo é geral é leitura minha. *Âncora: cap. 6, seção 6.4; recalculado dos artefatos (`results/distillation/bootstrap_lines.csv`).*
### [Cuidado]
- Não diga "todas as derrotas foram explicadas". Diga "duas foram diagnosticadas; fifa e diamonds_real seguem sem explicação".

## c9 · c9-reparos · L1 · R
### [Tela]
"Dois reparos baratos". Reordenar os 19 quantis: cruzamentos (mediana de 96% das linhas) somem; CRPS melhora ou empata em 20 de 20. Piloto conformal em 5 datasets: cobertura mais perto do nominal em 5/5 (aluno) e 3/5 (controle), com CRPS essencialmente inalterado.
### [Fala]
Dois reparos baratos. O primeiro: como cada quantil é previsto por árvores independentes, as curvas podem se cruzar, com o quantil de 70% acima do de 80%. Isso atinge uma mediana de 96% das linhas. Ordenar os 19 valores de cada linha resolve, e o CRPS melhora ou empata nos 20 datasets. O segundo ataca a cobertura: um passo de calibração no estilo conformal, em piloto de 5 datasets, aproximou a cobertura do nominal em 5 de 5 no aluno e 3 de 5 no controle, com CRPS essencialmente inalterado. É piloto, não resultado.
### [Se perguntarem]
- **(A72)** O que é cruzamento de quantis, e por que ordenar resolve? **R:** Nada obriga o quantil de 70% a ficar abaixo do de 80% quando cada um é ajustado em separado. Quando inverte, a previsão deixa de ser uma distribuição válida. Ordenar os 19 valores da linha restaura a ordem sem piorar a perda pinball total, e nenhuma conclusão do capítulo depende do reparo. O efeito é pequeno, abaixo de 1% na mediana. A dissertação não cita referência nesse ponto. *Âncora: cap. 2, seção 2.4; cap. 6, seção 6.6; magnitude do efeito no relatório estendido.*
- **(N58)** O piloto usou o CQR de Romano e coautores, com a garantia formal? **R:** Não exatamente; o texto diz "estilo CQR". O piloto fez uma correção por nível: para cada um dos 19 quantis, deslocou o valor previsto pelo quantil dos resíduos na calibração, sem o termo de amostra finita. Por isso não atribuo ao piloto a garantia formal do método padrão, e a dissertação diz o mesmo. A vantagem da versão por nível é corrigir a curva inteira, o que permite recalcular o CRPS. *Âncora: cap. 2, seção 2.4; `scripts/pilot_conformal.py`; relatório estendido.*
- **(N59)** A suposição de permutabilidade vale no piloto? **R:** No controle, sim. No aluno há uma ressalva, declarada antes de rodar: os rótulos do professor foram gerados sobre o pool inteiro, então as linhas de calibração participaram, pelo contexto do professor, dos alvos de treino do aluno. É uma quebra fraca, só no braço destilado, e um dos motivos de o piloto ter ficado como piloto. A dissertação declara essa ressalva. *Âncora: cap. 6, seção 6.6; relatório estendido (apêndice).*
- **(N60)** Por que o passo piorou a cobertura do controle em california? **R:** Porque ali o controle já cobria demais: prometia 80% e cobria 88%. Depois do passo foi para quase 90%, e a distância ao nominal subiu de 8 para 9,6 pontos. A minha leitura, que é inferência, é que o alvo binarizado produz muitos empates nos resíduos. A outra exceção, cps88wages, já estava a menos de um ponto do nominal. *Âncora: relatório estendido; `results/distillation/pilot_conformal.csv`.*
- **(N61)** O passo foi verificado nos 19 níveis ou só no intervalo central? **R:** O ajuste é feito nos 19 níveis. O piloto registrou o CRPS e a cobertura dos intervalos de 80 e de 90%; nas duas coberturas o placar é o mesmo, recalculado dos artefatos. Curvas de confiabilidade nível a nível depois do passo, eu não gerei. *Âncora: `results/distillation/pilot_conformal.csv`.*
### [Cuidado]
- Não diga "96% das linhas têm cruzamento". Diga "uma mediana de 96%, entre datasets e braços".
- Não diga "apliquei predição conformal e a cobertura fica garantida". Diga "um passo de calibração no estilo conformal, em piloto de 5 datasets, aproximou a cobertura do nominal".

## c9 · c9-r-conforme · L1 · R · NOVA
### [Tela]
Título "Predição conformal em três passos". 1: reservar um conjunto de calibração, fora do treino. 2: medir ali os erros do modelo (escores de não conformidade). 3: alargar ou estreitar o intervalo pelo quantil ⌈(n+1)(1−α)⌉/n desses escores. Garante cobertura média ≥ 1−α sob permutabilidade; não vale linha a linha. Aqui: piloto em 5 datasets, 5/5 (aluno) e 3/5 (controle), CRPS essencialmente inalterado. Legenda: contexto da literatura (Vovk et al., 2005; Romano et al., 2019).
### [Fala]
Predição conformal, em três passos. Isto é contexto da literatura, não resultado meu. Um: reservo um conjunto de calibração, fora do treino. Dois: meço ali os erros do modelo. Três: alargo ou estreito os intervalos pelo quantil desses erros, com uma pequena correção de amostra finita. A garantia é cobertura média de pelo menos o prometido, supondo só que os dados são permutáveis, isto é, que a ordem das linhas não carrega informação. Não vale linha a linha. No meu trabalho há só um piloto nesse estilo, em 5 datasets. Conformalizar ajusta a largura; destilar traz a forma.
### [Se perguntarem]
- **(A97)** O que a predição conformal garante, e o que ela não faz? **R:** Isto é contexto da literatura. Ela garante que, na média de todas as linhas, o intervalo cobre pelo menos o prometido, sem supor a distribuição dos dados, só a permutabilidade. Não garante cobertura para cada linha ou subgrupo, não torna a distribuição mais nítida, e custa dados reservados para calibração. Num exemplo inventado: o modelo promete 80% e cobre 60%; o método alarga os intervalos até a promessa valer na média. *Âncora: cap. 2, seção 2.4 (Vovk et al., 2005; Romano et al., 2019); versão longa no bloco de campos vizinhos.*
- **(A98)** Se isso conserta a cobertura, por que não conformalizar o controle, ou um QRF, e dispensar o professor? **R:** No piloto, o passo aproximou a cobertura nos dois braços e o CRPS quase não se moveu: nos três datasets em que o aluno vencia, continuou vencendo. Conformalizar o controle conserta a largura dele, mas não lhe dá a forma que o aluno herdou do professor. Os limites são claros: é um piloto, a combinação não foi medida nos 20, e um QRF conformalizado não foi medido. Onde o QRF já vence, a regra manda ficar com ele. *Âncora: cap. 6, seções 6.6 e 6.9; "não medida nos 20" no relatório estendido.*
- **(A98)** A cobertura do próprio professor não é garantida por ele ser bayesiano? **R:** Como contexto: um intervalo bayesiano só tem cobertura correta se o prior estiver bem especificado para os dados em mãos, e isso não se verifica de antemão. A garantia conformal não depende disso. O relatório estendido registra que o professor fica na faixa em 15 de 20 e cobre demais nos outros 5. *Âncora: cap. 2, seções 2.2, 2.4 e 2.7 (Park et al., 2026); contagem recalculada dos artefatos.*
### [Cuidado]
- Não atribua ao piloto a fórmula da tela nem a garantia formal. Diga "a fórmula e a garantia são do método padrão; o piloto usa uma correção por nível, no estilo conformal".
- Não diga "destilado e conformalizado resolve a cobertura". Diga "são complementares num piloto de 5 datasets; a combinação não foi medida nos 20".

## c9 · c9-calib · L1 · R
### [Tela]
Curvas de confiabilidade do professor, do aluno e do controle. A regra de leitura: o que decide é a inclinação, não a posição da curva em relação à diagonal.
### [Fala]
A curva de confiabilidade mostra, para cada um dos 19 níveis, em que fração dos casos o valor real ficou abaixo do quantil previsto. Um modelo calibrado segue a diagonal. A cobertura do intervalo de 80% é a diferença entre as alturas da curva em 0,90 e em 0,10. Por isso o que decide é a inclinação entre esses dois pontos, e não a posição da curva em relação à diagonal. Curva mais plana que a diagonal: intervalos estreitos, cobre de menos. Mais íngreme: intervalos largos, cobre demais.
### [Se perguntarem]
- **(A98)** Uma curva inteira acima da diagonal não quer dizer que o modelo cobre demais? **R:** Não, esse atalho não vale. Num exemplo inventado: a curva passa por 0,15 no nível 0,10 e por 0,95 no nível 0,90. Está toda acima da diagonal, e a cobertura do intervalo central é 0,95 menos 0,15, exatamente 80%. Os quantis estão deslocados, mas a largura está certa. *Âncora: cap. 2, seção 2.4; cap. 6, seção 6.6.*
- **(N48)** O próprio professor é bem calibrado? Se não é, o que o aluno herda? **R:** Em geral sim, melhor que os alunos, mas não sempre. Recalculando dos artefatos, o professor fica na faixa de ±5 pontos em 15 dos 20 datasets e, nos outros 5, cobre demais. O aluno não herda esse defeito do mesmo jeito: tende ao contrário, a cobrir de menos, em 9 dos 10 em que falha. A dissertação não apresenta essas contagens do professor; o mecanismo do estreitamento não foi testado. *Âncora: recalculado dos artefatos (`results/distillation/`); cap. 2, seção 2.4.*
### [Cuidado]
- Não diga "acima da diagonal, sobrecobre". Diga "o que decide a cobertura do intervalo central é a inclinação entre os dois níveis".

## c9 · c9-r-confiab · L1 · R · NOVA
### [Tela]
"Calibração e curva de confiabilidade, do zero": calibrado = quando diz 80%, acontece em cerca de 80% · curva: para cada nível τ, a fração de alvos abaixo do quantil previsto; calibrado = diagonal · acima da diagonal: quantil alto demais ali · o intervalo depende da inclinação · curva em S: caudas erradas, centro certo (fps_benchmark: 8,2% no nível 0,20) · a tese não mediu a calibração de classificadores.
### [Fala]
Calibrado quer dizer honesto sobre a própria incerteza: quando diz 80%, acontece em cerca de 80% das vezes. A curva de confiabilidade verifica isso nível a nível: para cada quantil, a fração de alvos que ficou abaixo dele. Calibrado é a diagonal. Para intervalos, o que decide é a inclinação da curva, não a posição. Um S em volta da diagonal quer dizer caudas erradas e centro certo, como o do TabPFN em fps_benchmark.
### [Se perguntarem]
- **(F06)** Por que a inclinação, e não a posição? **R:** Porque a cobertura do intervalo de 0,10 a 0,90 é a diferença entre as frações nesses dois níveis. Curva mais inclinada que a diagonal entre eles: intervalo largo demais, sobrecobertura. Mais plana: estreito demais. Não vale o atalho "acima da diagonal quer dizer sobrecobre". *Âncora: cap. 2, seção 2.4.*
- **(F05)** A tese mede calibração de classificadores? **R:** Não. Mede a calibração dos modelos de quantis da destilação. A calibração das probabilidades dos classificadores do benchmark não foi medida; é um limite. *Âncora: cap. 2, seção 2.4; cap. 6, seção 6.6.*
- **(F05)** O que protege a calibração do aluno? **R:** A rotulagem fora da dobra: numa ablação de quatro datasets, mantém a cobertura do aluno 0,5 a 5,1 pontos percentuais mais perto do nominal. Protege a calibração, não a acurácia. *Âncora: cap. 6, seção 6.6.*
### [Cuidado]
- Nota: a legenda da figura na dissertação já traz a ressalva de cpu_activity (as curvas ficam perto da diagonal, mas a cobertura central do controle é 0,72); ao citar a figura, diga o 0,72 junto.

## c9 · c9-e1 · L1 · P
### [Tela]
Dois placares: 17/20 contra o melhor de QRF e NGBoost padrão; 12/20 contra o oráculo de quatro alternativas. Legenda: depende de como se pergunta.
### [Fala]
E quem dispensa o professor? O QRF é uma floresta que lê os quantis dos alvos guardados em cada folha. O NGBoost faz boosting dos parâmetros de uma distribuição. Em configuração padrão, o aluno vence o melhor dos dois em 17 de 20. Contra um oráculo, que escolhe a melhor de quatro alternativas olhando o teste, vence em 12 de 20, p de 0,25: não significativo. Não domina.
### [Se perguntarem]
- **(A73)** O que é o oráculo de quatro alternativas? **R:** Para cada dataset, toma-se a melhor de quatro opções sem professor: o controle, uma previsão pontual com resíduo gaussiano, o QRF e o NGBoost. É oráculo porque a escolha usa o resultado no próprio teste, informação que ninguém tem antes. Essa seleção favorece demais a alternativa. Contra ela o aluno vence em 12 de 20, p de 0,25. *Âncora: cap. 6, seção 6.7.*
- **(G32)** Por que dois números para a mesma comparação? **R:** Porque respondem a perguntas diferentes. O 17 de 20, com p de 0,0013, responde: o aluno é redundante com um clássico em configuração padrão? Não é. O 12 de 20 responde: o aluno vence a melhor alternativa barata, se eu pudesse adivinhar a certa em cada dataset? Não de forma significativa. A frase correta junta os dois: vence o melhor de dois clássicos padrão na maioria, e não a melhor de quatro escolhida dataset a dataset. *Âncora: cap. 6, seção 6.7.*
- **(A73)** Os clássicos foram ajustados? **R:** Não, rodaram em configuração padrão, e essa assimetria está declarada. A leitura é "padrão forte", não "clássico ajustado ao limite". O NGBoost foi usado com distribuição normal. E a E1 foi registrada com a execução já iniciada. *Âncora: cap. 6, seções 6.2 e 6.7; detalhes de configuração no relatório estendido.*
### [Cuidado]
- Não diga "o aluno vence os métodos clássicos". Diga "vence o melhor de QRF e NGBoost padrão em 17 de 20; contra o oráculo de quatro alternativas, 12 de 20, p de 0,25".

## c9 · c9-qrf3 · L1 · R
### [Tela]
"As três derrotas para o QRF": wine_quality, o QRF padrão vence até o professor; california (alvo binarizado), QRF com CRPS 0,084; physiochemical_protein, professor 1,212, controle 1,785, QRF 1,528, aluno 1,736.
### [Fala]
As três derrotas para o QRF têm nome. Em wine_quality, o QRF padrão vence até o professor; é o único dos 20 em que um clássico faz isso. Em california, de alvo binarizado, o QRF tem CRPS 0,084 contra 0,109 do aluno. Em physiochemical_protein, o professor tem 1,212, o QRF 1,528, o aluno 1,736 e o controle 1,785: o aluno ganha do controle, mas o QRF chega mais perto do professor. É por isso que a regra manda testar um QRF padrão antes de destilar.
### [Se perguntarem]
- **(A73)** Como o QRF e o NGBoost produzem uma distribuição? **R:** O QRF é uma floresta aleatória que guarda em cada folha todos os alvos de treino e lê os quantis dessa distribuição empírica. O NGBoost faz boosting dos parâmetros de uma distribuição; aqui, uma normal, com média e desvio para cada linha. O limite do segundo é a forma sempre simétrica. *Âncora: cap. 2, seção 2.4 (Meinshausen, 2006; Duan et al., 2020); cap. 6, seção 6.7.*

## c9 · c9-latc · L1 · R
### [Tela]
"E os clássicos são mais rápidos": QRF 4,1 a 21,4 µs por linha; NGBoost 12,2 a 31,9; aluno 99 a 169, nos casos medidos.
### [Fala]
E os clássicos ainda são mais rápidos. O QRF serve entre 4,1 e 21,4 microssegundos por linha. O NGBoost, entre 12,2 e 31,9. O aluno, entre 99 e 169, nos três datasets em que medi. Então, onde o QRF já acerta tanto quanto o aluno, ele ganha também no custo, e não há motivo para destilar. O aluno se justifica onde sobra vantagem do professor que os clássicos não alcançam.
### [Se perguntarem]
- **(N46)** Por que o aluno, que é um XGBoost, é mais lento que uma floresta? **R:** O aluno tem 19 saídas e herda hiperparâmetros pesados do benchmark. Em california, recalculando dos artefatos, o XGBoost pontual do mesmo pipeline serve a 2,6 microssegundos por linha, o controle de quantis a 50 e o destilado a 99. A dissertação afirma a ordem de grandeza, cerca de cem microssegundos, e não decompõe a causa; por que destilado e controle diferem entre si também não foi investigado. *Âncora: cap. 6, seções 6.5 e 6.7; recalculado dos artefatos (`results/distillation/pareto.csv`).*

## c9 · c9-mlp · L1 · R
### [Tela]
"A família do aluno importa". CRPS do MLP-quantil só com rótulos reais contra o XGBoost destilado: california (alvo binarizado) 0,110 e 0,109; kin8nm 0,047 e 0,064. O MLP-quantil colapsa em year_prediction (CRPS 9,66, sobrecobertura quase total), e destilá-lo o resgata (4,91). Nenhuma família de aluno domina; a destilação oferece robustez entre regimes; resgate observado em um dataset [relatório estendido].
### [Fala]
Testei também outra família de aluno, uma rede MLP com saída de quantis. Isto está no relatório estendido. Treinada só nos rótulos, sem professor, ela iguala o aluno destilado em california, 0,110 contra 0,109, e é melhor em kin8nm, 0,047 contra 0,064. Mas desaba em year_prediction, com CRPS de 9,66 e intervalos que cobrem quase tudo. Treinada nas curvas do professor, volta a 4,91. Nenhuma família de aluno domina. O resgate foi observado em um dataset só; não afirmo que destilar sempre ajuda a rede.
### [Se perguntarem]
- **(A74)** O que esse colapso e esse resgate sugerem? **R:** Duas coisas, e só sugerem. A família do aluno importa: em datasets pequenos e numéricos, uma rede de quantis sem professor já resolve. E nenhuma família domina: a mesma rede desaba num dataset grande. A causa do colapso a dissertação não diagnostica. E o resgate é um caso: em california e wine_quality, a rede destilada é pior que a de rótulos, e mesmo resgatada ela fica atrás do controle XGBoost em year_prediction. *Âncora: relatório estendido; na versão curta só a consequência, na regra (cap. 6, seção 6.9).*
### [Cuidado]
- Não diga "a destilação resgata MLPs". Diga "o resgate foi observado em um dataset; a causa do colapso não foi diagnosticada".

## c9 · c9-h3reg · L1 · R
### [Tela]
"H3, como registrada, não se confirmou": dominância só em year_prediction, a 169 µs por linha, acima da faixa pré-registrada; em california o aluno é 15,6% pior que a configuração mais barata do professor; em kin8nm, refutada.
### [Fala]
A H3 dizia: existe uma faixa de latência, até cerca de cem microssegundos por linha, em que o aluno domina o professor comprimido. Dominar é ser melhor nos dois eixos, qualidade e custo. Isso só acontece em year_prediction, e a 169 microssegundos, acima da faixa registrada. Em california, dentro da faixa, o aluno é 15,6% pior em CRPS que a configuração mais barata do professor. Em kin8nm, a hipótese é refutada. A H3, como foi escrita, não se confirmou. Eu não reescrevo a hipótese depois do fato.
### [Se perguntarem]
- **(A75)** Qual é a diferença entre "dominar" e "não ser dominado"? **R:** Dominar é ser melhor nos dois eixos ao mesmo tempo. Não ser dominado é mais fraco: ninguém é melhor nos dois, mas isso inclui o caso em que o aluno é mais rápido e pior. Em california, dentro da faixa, o aluno é só não dominado, porque nenhuma configuração do professor opera abaixo de 245 microssegundos por linha. *Âncora: cap. 6, seção 6.5.*
- **(A61)** A H3 foi refutada ou não confirmada? **R:** Não confirmada como registrada: há dominância em um dataset, fora da faixa escrita; dentro da faixa, só não dominância em outro; e refutação no terceiro. É o vocabulário do capítulo, e eu o mantenho. *Âncora: cap. 6, seções 6.2 e 6.5.*

## c9 · c9-paretofig · L1 · R
### [Tela]
Figura: o plano de CRPS contra latência, em escala logarítmica, com o professor, as suas versões baratas e o aluno.
### [Fala]
Este é o mapa inteiro. No eixo horizontal, a latência, em escala logarítmica: cada passo é dez vezes mais lento. No vertical, o CRPS, em que mais baixo é melhor. Cada ponto é uma configuração: o professor completo, as versões dele com menos contexto ou menos membros, e o aluno. O que interessa é o canto de baixo à esquerda, bom e barato. A fronteira é o conjunto de pontos que nenhum outro supera nos dois eixos ao mesmo tempo. A próxima tela lê esse mapa em três datasets.
### [Cuidado]
- Não compare a altura dos pontos entre painéis de datasets diferentes. O CRPS está na unidade de cada alvo.

## c9 · c9-pareto · L1 · P
### [Tela]
Três datasets, três formas de baratear, na mesma régua. year_prediction: aluno com CRPS 4,43 a 169 µs; professor que o supera, 4.576 µs. california (alvo binarizado): aluno 0,109 a 99 µs; professor 0,094 a 245 µs. kin8nm: professor de 1 membro, 0,040 a 150 µs; aqui encolher o ensemble vence. Nota: CRPS na unidade de cada dataset; não comparar entre datasets.
### [Fala]
Fronteira de serviço é comparar, na mesma régua de CRPS e latência, três caminhos: destilar, dar menos contexto ao professor ou encolher o ensemble, o número de vezes que ele roda por previsão. Em year_prediction ganha o aluno: o professor mais barato que o supera custa 27 vezes a latência. Em california, o professor barato acerta mais. Em kin8nm, basta um membro.
### [Se perguntarem]
- **(A75)** Por que encolher o ensemble vence no kin8nm? **R:** Porque ali o professor já é barato. Com um membro em vez de oito, o TabPFN serve a 150 microssegundos por linha, praticamente o mesmo que o aluno, e entrega CRPS de 0,040 contra 0,064. Mesma latência, qualidade bem melhor. O ponto fino: a vantagem relativa do professor ali é grande, 44%. É um caso de latência, não de vantagem pequena. Ligar isso ao contexto pequeno do dataset é leitura minha. *Âncora: cap. 6, seção 6.5.*
- **(N62)** Vocês mediram as alavancas combinadas, um membro só e contexto reduzido ao mesmo tempo? **R:** Não. A fronteira mede cada alavanca do professor em separado. A combinação não foi medida, e é possível que chegasse ainda mais perto da faixa do aluno. Por isso a regra fala das configurações baratas "entre as medidas". E são três datasets, numa única placa de vídeo, com a latência do professor numa única passagem cronometrada. *Âncora: cap. 6, seção 6.5; ausência verificada em `results/distillation/pareto.csv`.*
- **(N63)** O aluno de quantis serve também como modelo pontual? **R:** Não. A mediana dele é pior em RMSE que um XGBoost pontual treinado nos rótulos; em year_prediction, 9,12 contra 8,67, recalculado dos artefatos. Quem só precisa de um número deve usar o modelo pontual. *Âncora: recalculado dos artefatos (`results/distillation/pareto.csv`); relatório estendido.*
- **(N46)** Por que a latência do aluno fica em 99 a 169 e não perto do 0,33 do XGBoost? **R:** São 19 saídas, cada uma com as suas árvores, e hiperparâmetros herdados pesados. A dissertação dá a ordem de grandeza e não decompõe a causa. *Âncora: cap. 6, seção 6.5; recalculado dos artefatos.*
### [Cuidado]
- Não diga "o aluno é 880 vezes mais rápido que o professor" como manchete. O 1/880 do cap. 6 é contra o professor de contexto cheio; diga junto "27 vezes contra a configuração mais barata do professor que o supera". O 7,4× e o 2,5× estão no relatório estendido.
- Não diga "o aluno domina o professor". Só há dominância em um dos três datasets, e fora da faixa registrada.

## c9 · c9-latp · L1 · R
### [Tela]
"A distância de serviço, em fatores": 7,4× a 880×, aluno contra o professor de contexto cheio, conforme o dataset (relatório estendido, de pareto.csv). Em california, 2,5× contra a configuração mais barata do professor, que tem CRPS melhor (0,094 contra 0,109). Em year_prediction, 27× contra a mais barata que supera o aluno.
### [Fala]
Em fatores. Contra o professor de contexto cheio, o aluno é de 7,4 a 880 vezes mais rápido, conforme o dataset; esse par vem do relatório estendido. A variação existe porque a latência do aluno quase não muda e a do professor cresce com o contexto. A comparação mais justa é contra a configuração barata do professor. Em year_prediction, 27 vezes, contra a mais barata que supera o aluno; esse número está na dissertação. Em california, 2,5 vezes, mas ali o professor barato tem CRPS melhor, 0,094 contra 0,109.
### [Se perguntarem]
- **(G32)** O que é a fronteira de serviço, e quais são os dois pares de fatores? **R:** É a comparação de três formas de baratear o professor na mesma régua. O primeiro par, 7,4 a 880 vezes, é contra o professor de contexto cheio e está no relatório estendido. O segundo é contra a configuração barata do professor: 27 vezes em year_prediction, que está na dissertação, e 2,5 vezes em california, que como fator só aparece no relatório estendido. A palavra "competitiva" muda de sentido: em california a configuração barata já é melhor que o aluno; em year_prediction é a mais barata que o supera. *Âncora: cap. 6, seção 6.5 (27×; 99 contra 245 µs); relatório estendido (7,4× a 880× e 2,5×).*
- **(N64)** Por que o fator varia de 7 a 880 vezes? **R:** Porque a latência do aluno fica entre 99 e 169 microssegundos por linha em qualquer dataset, e a do professor depende do tamanho do contexto que ele carrega. No kin8nm o contexto tem cerca de 6.500 linhas e o professor leva perto de mil microssegundos por linha. No year_prediction são 50 mil linhas e quase 150 mil microssegundos. O fator acompanha o contexto. *Âncora: cap. 2, seção 2.2; recalculado dos artefatos (`results/distillation/pareto.csv`).*
### [Cuidado]
- Ao citar 7,4× ou 2,5×, diga "do relatório estendido". Na versão que a banca lê estão o 880 do year_prediction (cap. 6, abertura) e o 27× (seção 6.5).

## c9 · c9-colat · L1 · R
### [Tela]
"Dois achados colaterais, com valor próprio". Encolher o ensemble do TabPFN de 8 para 1 membro melhorou o RMSE em california (0,2521 contra 0,2555) a 1/7 da latência. A última duplicação de contexto (25 mil → 50 mil linhas) em year_prediction exige o modo de economia de memória na GPU de 16 GB e custa 3,3× a latência (148,6 contra 45,1 ms por linha) por 0,05 de RMSE.
### [Fala]
Dois achados colaterais. Primeiro: em california, rodar o TabPFN com 1 membro em vez de 8 melhorou o RMSE, 0,2521 contra 0,2555, a um sétimo da latência. Encolher o ensemble é a primeira alavanca a testar, e às vezes sai de graça. Segundo: em year_prediction, dobrar o contexto de 25 mil para 50 mil linhas exige o modo de economia de memória numa placa de 16 GB e custa 3,3 vezes a latência, por 0,05 de RMSE. Os dois valem por si, mesmo sem destilação.
### [Se perguntarem]
- **(A75)** Um membro melhor que oito não é estranho? **R:** É um dataset, de alvo binarizado, e a diferença é pequena. O que a dissertação tira disso é uma sugestão de ordem: testar o encolhimento do ensemble primeiro, porque é barato e às vezes não custa acerto. Não afirmo que um membro basta em geral. *Âncora: cap. 6, seção 6.5; o achado do contexto de 50 mil linhas está no relatório estendido.*

## c9 · c9-e3 · L1 · R
### [Tela]
Perfil do ganho por nível τ, de 0,05 a 0,95, em forma esquemática: até cerca de 8% nas caudas, cerca de 1% no centro. τ = 0,90: faltar custa 9× sobrar. Custo ≤ controle em 18 de 20 (E3 confirmada).
### [Fala]
A E3 é um experimento de decisão. Num exemplo: reservo capacidade, e faltar custa nove vezes mais do que sobrar. Quem decide assim não quer a média; quer o quantil 0,90, o valor que só é ultrapassado em 10% das vezes. Simulei essa decisão com o quantil do aluno e com o do controle, e medi o custo no teste. O aluno custa menos ou igual em 18 dos 20 datasets. O ganho mora nas caudas: cerca de 8% ali, contra 1% no centro. Mas atenção ao que isso prova, na próxima tela.
### [Se perguntarem]
- **(A76)** O que é esse custo de decisão assimétrico? **R:** É o custo de reservar uma quantidade quando faltar e sobrar têm preços diferentes. Com faltar custando nove vezes sobrar, a reserva que minimiza o custo esperado é o quantil 0,90. Num exemplo inventado, com dez demandas possíveis, reservar o nono valor em vez do valor do meio derruba o custo médio para cerca de um terço. As hipóteses e o nível 0,90 foram escritos antes de qualquer leitura; o resultado é 18 de 20, p de 0,0002. *Âncora: cap. 6, seções 6.2 e 6.8.*
- **(A76)** Por que τ = 0,90? **R:** Porque faltar custa 9 e sobrar custa 1, e a reserva que minimiza o custo esperado é o quantil 9/(9 + 1) = 0,90, a solução clássica do problema do jornaleiro. *Âncora: cap. 6, seção 6.8, Eq. do jornaleiro.*
### [Cuidado]
- Não diga "o aluno reduz o custo em 8%". Diga "até cerca de 8% nas caudas e cerca de 1% no centro, na mediana, contra o controle".

## c9 · c9-lim-e3 · L1 · R
### [Tela]
"Não é evidência independente: é o mesmo ganho de CRPS, dito como custo."
### [Fala]
A E3 não é evidência independente. Por construção, o custo dessa decisão é a perda pinball no nível 0,90, e o CRPS é a média das pinballs em todos os níveis. São os mesmos modelos, o mesmo teste e a mesma perda. A E3 é o mesmo ganho de CRPS, olhado num nível só e dito na unidade do problema. Ela acrescenta resolução: mostra em que níveis o ganho está. Não acrescenta um teste novo, e eu não a conto como replicação.
### [Se perguntarem]
- **(A76)** Então por que reportar a E3? **R:** Porque ela traduz o ganho para a unidade de quem decide e mostra onde ele está: nas caudas, não no centro. Quem tem custo simétrico e só usa o centro da distribuição ganha cerca de 1%, e aí o modelo de rótulos reais, mais simples, é a ferramenta certa. O que não faço é somar a E3 ao placar principal como se fosse uma segunda confirmação. *Âncora: cap. 6, seção 6.8; a recomendação para custo simétrico está no relatório estendido.*
### [Cuidado]
- Não diga "três experimentos independentes confirmam". Diga "a E3 reexpressa o ganho de CRPS como custo; não é evidência independente".

## c9 · c9-portao · L1 · R
### [Tela]
"O portão de vantagem": vantagem relativa do professor acima da mediana (cerca de 13,6%), retenção positiva em 10 de 10; as quatro falhas caem na metade de baixo; verificado só na versão oráculo.
### [Fala]
O portão de vantagem é a pré-condição da regra: só vale destilar se o professor for claramente melhor que o controle. Medi essa vantagem em termos relativos e dividi os 20 datasets pela mediana, cerca de 13,6%. Na metade de cima, a retenção é positiva em 10 de 10. As quatro falhas caem todas na metade de baixo. O limite: a vantagem foi medida no próprio teste, a versão oráculo, com informação que ninguém tem antes. A versão que o praticante calcularia, dentro do treino, não foi avaliada.
### [Se perguntarem]
- **(A77)** Então devo destilar sempre que a vantagem passar de 13,6%? **R:** Não. O 13,6% é a mediana destes 20 datasets, vista depois dos dados; não é um limiar recomendado nem registrado. E o portão prevê o sinal do efeito, não o tamanho. O que a análise mostra é uma descrição do que aconteceu, e eu a apresento assim. *Âncora: cap. 6, seção 6.9; o detalhe de que prevê o sinal e não a magnitude está no relatório estendido.*
### [Cuidado]
- Não diga "regra validada" nem "limiar de 13,6%". Diga "pré-condição verificada só na versão oráculo, nos mesmos 20 datasets".

## c9 · c9-regra · L1 · P
### [Tela]
Três losangos de decisão: O log muda o quadro? Um QRF padrão resolve? Sobra vantagem do professor? Seta: então destilar (ou encolher o ensemble). Rodapé: três perguntas baratas, antes de treinar o aluno.
### [Fala]
Daí, uma regra: três perguntas baratas antes de treinar o aluno. Uma transformação do alvo, como o logaritmo, muda o quadro? É diagnóstico, não resgate. Um QRF padrão, que custa segundos, já resolve? Em 3 dos 20 ele vence o aluno. Sobra vantagem do professor sobre o controle? Uma rotulagem mede isso. Só então destilar, ou encolher o ensemble, se um membro couber na latência.
### [Se perguntarem]
- **(A77)** A terceira pergunta é mesmo verificável antes de treinar o aluno? **R:** Em princípio, sim: uma única rotulagem fora da dobra mede a vantagem do professor dentro do treino, ao custo de minutos a poucas horas, e é preciso treinar o controle. O que falta é a avaliação: eu só verifiquei o portão com a vantagem medida no teste. A versão que o praticante calcularia não foi avaliada. *Âncora: cap. 6, seção 6.9.*
- **(A73)** Por que o QRF vem antes do professor na regra? **R:** Porque custa segundos, serve mais rápido que o aluno, de 4,1 a 21,4 microssegundos por linha, e em 3 dos 20 datasets vence o aluno. Onde ele resolve, não há motivo para pagar a rotulagem do professor. *Âncora: cap. 6, seções 6.7 e 6.9.*
- **(A75)** E quando encolher o ensemble em vez de destilar? **R:** Quando um único membro do professor já roda na latência do aluno, como no kin8nm. Aí o professor encolhido entrega qualidade melhor pelo mesmo custo. *Âncora: cap. 6, seções 6.5 e 6.9.*
### [Cuidado]
- Não diga "regra validada" nem "o log resgata os datasets de preço". Diga "regra derivada dos resultados; o log é diagnóstico, com efeito misto e marginal na ablação".

## c9 · c9-naosep · L1 · R
### [Tela]
"O que não foi separado": nenhum braço destila de um professor sem pré-treino; o ganho não separa o que o prior sabe do efeito de regredir em alvos suavizados.
### [Fala]
Uma limitação que declaro. O aluno melhora ao aprender das curvas do professor, mas há duas explicações possíveis. Uma: o professor traz conhecimento de fora, do pré-treino. Outra: qualquer curva suave de quantis é um alvo mais fácil de aprender do que um único valor ruidoso por linha, venha de onde vier. Para separar as duas, eu precisaria de um braço com um professor sem pré-treino. Esse braço não foi rodado. O que eu meço é o efeito total de destilar deste professor, não a parcela que vem do conhecimento prévio.
### [Se perguntarem]
- **(A78)** Como seria esse braço que faltou? **R:** A dissertação não descreve; o que segue é proposta minha. Manter tudo igual, o pool, as dobras, os 19 níveis, o mesmo aluno, e trocar só o professor por um modelo distribucional treinado do zero no próprio pool, por exemplo um QRF rotulando fora da dobra. Se esse aluno ganhasse do controle tanto quanto o do TabPFN, o ganho seria da suavização. Se ganhasse menos, a diferença seria a parcela do professor pré-treinado. *Âncora: cap. 6, seção 6.10 (a limitação); o desenho do braço é inferência.*
- **(A78)** Há algum indício de que o ganho vem do professor? **R:** Dois indícios indiretos, e nenhum separa as explicações. O aluno vence o QRF direto em 17 de 20, e a retenção se concentra onde a vantagem do professor é maior. Os dois são compatíveis com "o que passa é o que o professor sabe a mais", mas não testam um professor sem pré-treino. *Âncora: cap. 6, seções 6.7, 6.9 e 6.10.*

## c9 · c9-limf · L1 · P
### [Tela]
"A regra nasceu nos mesmos 20 datasets e não foi testada fora deles." Portão de vantagem verificado só na versão oráculo. O que fica desta cena: a forma se transfere, a média não, e o tamanho é dito inteiro.
### [Fala]
A regra nasceu nos mesmos 20 datasets e não foi testada fora deles. A pré-condição, o portão de vantagem, que exige o professor claramente melhor que o controle, só foi verificada com informação do teste. Nenhum braço usa professor sem pré-treino: não separo o conhecimento dele do efeito de aprender alvos mais suaves. Fica: a forma se transfere, a média não. A próxima cena dá o tamanho certo.
### [Se perguntarem]
- **(A77)** O que quer dizer "verificado só na versão oráculo"? **R:** Quer dizer que a vantagem do professor foi medida no conjunto de teste, o mesmo em que meço o resultado. Na prática ninguém tem o teste antes; o praticante mediria a vantagem dentro do treino, e essa versão eu não avaliei. Na metade de cima, a retenção é positiva em 10 de 10, mas isso é uma descrição do que aconteceu, não uma regra testada. *Âncora: cap. 6, seções 6.9 e 6.10.*
- **(A78)** De onde vem o ganho: do pré-treino do professor ou de alvos mais fáceis? **R:** Eu não separo. Nenhum braço destila de um professor sem pré-treino, e é uma limitação declarada. O que meço é o efeito total de destilar deste professor. *Âncora: cap. 6, seção 6.10.*
- **(G32)** Em uma frase, qual é a regra de decisão e qual é o seu estatuto? **R:** Antes de destilar, três checagens baratas: uma transformação do alvo como diagnóstico, um QRF padrão, e a vantagem do professor medida por uma rotulagem. O estatuto: derivada nos mesmos 20 datasets, com o portão verificado só na versão oráculo, um professor, só regressão. *Âncora: cap. 6, seções 6.9 e 6.10.*
- **(A90)** Posso levar esse aluno para produção? **R:** O aluno é resultado de pesquisa; levá-lo à produção exige rever esses termos: os dois foundation models têm licença não comercial, e a do TabPFN-2.5 proíbe usar as saídas para destilar um modelo competitivo com ele. A resposta completa está na cena das limitações. *Âncora: cap. 7, seção 7.4; texto integral das cláusulas no relatório estendido.*
### [Cuidado]
- Não diga "regra validada" nem "condições verificadas a priori". Diga "regra derivada nos mesmos 20 datasets; a pré-condição é mensurável antes, mas só foi verificada na versão oráculo".
- Não diga "o aluno herda o conhecimento do pré-treino". Diga "o ganho não separa o prior do professor do efeito de regredir em alvos suavizados".

---

# Cena 10: No tamanho certo

> Tempo do caminho principal: 2,1 min · 4 paradas principais · 5 de reserva
> Ideia da cena em uma frase: o resultado da destilação é dito no tamanho exato, com o que ele é de um lado, o que ele não é do outro, e o que já existia antes dele.
> De onde venho e para onde vou: venho da cena 9, que mostrou a destilação número a número, e vou para a cena 11, que confere cada hipótese escrita antes contra o que aconteceu.

## c10 · c10-cap · P
### [Tela]
Cartela da cena: "CENA 10 · No tamanho certo · O que a destilação é, e o que não é?". Não há números na tela.
### [Fala]
Relembro o termo: destilar é treinar um aluno barato para imitar as saídas de um professor caro. Depois de tantos números, a impressão pode ficar maior, ou menor, do que o resultado merece. Esta cena põe o resultado no tamanho certo: o que ele é e o que não é. Começo pelo que é.
### [Cuidado]
- Não diga "breakthrough" nem "avanço decisivo". Diga "um resultado modesto, medido com controle, com os negativos reportados".
- Não diga "primeira destilação de foundation model tabular". A destilação de foundation models tabulares é do Pocket FM. Diga "a primeira evidência, até onde alcançam as verificações datadas deste trabalho, de que parte da vantagem distribucional passa para o aluno".

## c10 · c10-quadro · L1 · P
### [Tela]
Quadro de duas colunas. Coluna "É": a primeira evidência, até onde alcançam as verificações datadas deste trabalho, sob desenho pré-registrado com controles pareados, de que parte da vantagem distribucional de um foundation model tabular passa para um aluno GBDT a cerca de 10² µs por linha; um negativo robusto; uma regra de quando destilar. Coluna "Não é": um ganho grande (1,4 a 2,8% de CRPS na mediana); geral; calibrado por construção; livre para uso comercial. A legenda destaca a primeira linha da coluna "É".
### [Fala]
O professor é um foundation model tabular: um modelo pré-treinado que prevê num dataset novo sem ser treinado nele. O aluno é um GBDT, um comitê de árvores, a cerca de cem microssegundos por linha. É a primeira evidência, até onde alcançam as verificações datadas deste trabalho, de que parte da vantagem do professor em prever distribuições passa para esse aluno, contra um controle idêntico sem professor. Agora, o tamanho.
### [Se perguntarem]
- **(A84)** O que quer dizer "até onde alcançam as verificações datadas"? **R:** Quer dizer que conferi a literatura em datas registradas, de julho a 23 de novembro de 2026, e não afirmo nada além delas. A frase "primeira evidência" é a formulação do memorando de novidade do projeto, e eu a digo sempre com essa ressalva. A dissertação que a banca leu é mais contida: ela descreve a lacuna como uma composição de peças já existentes e diz que não reivindica a primeira destilação de foundation models tabulares. *Âncora: cap. 2, seções 2.7 e 2.8; relatório estendido (datas das buscas); `docs/memo-novidade-destilacao.md`.*
- **(N65)** A última busca é de 23 de novembro. E se saiu algo depois? **R:** Então a frase precisa ser lida com a data, e é por isso que a ressalva vem junto. O campo anda em ciclos de meses. O memorando registra até o que derrubaria a alegação: a Prior Labs estender o seu motor de destilação à regressão distribucional. Se algo assim apareceu depois de 23 de novembro, cai o adjetivo "primeira", não a medição. A contribuição não depende do adjetivo: depende do desenho com controle pareado e dos negativos reportados. *Âncora: relatório estendido (apêndice, cronologia das buscas); `docs/memo-novidade-destilacao.md`. Nenhuma busca nova foi feita depois de 23/11/2026.*
- **(A84)** O que é "controle pareado" e "pré-registrado"? **R:** O controle é o mesmo XGBoost de 19 saídas, com a mesma arquitetura, as mesmas variáveis e os mesmos hiperparâmetros, treinado nos rótulos reais em vez das curvas do professor. Entre os dois braços mudam o alvo e, com ele, a perda. Pré-registrado quer dizer que as hipóteses H1 a H3 e os critérios foram escritos e datados em 15 de julho de 2026, antes de rodar. O teste de sinal que julga o 16 de 20 foi fixado numa leitura intermediária, e isso está declarado. *Âncora: cap. 6, seções 6.1 e 6.2.*
### [Cuidado]
- Não diga "primeira evidência" sem a ressalva. Diga sempre "a primeira evidência, até onde alcançam as verificações datadas deste trabalho".
- Não diga "primeira destilação de foundation model tabular". Diga "não reivindico a primeira destilação; ela é do Pocket FM, em classificação".
- Não diga "aluno de microssegundos". Diga "cerca de cem microssegundos por linha" (medido: 99 a 169).
- Não diga "a vantagem do professor passa para o aluno". Diga "parte da vantagem": 12 a 19% na mediana, com a cobertura do aluno fora da faixa em 10 de 20.

## c10 · c10-quadro · L2 · P
### [Tela]
Mesmo quadro. A legenda destaca a primeira linha da coluna "Não é": um ganho grande, com 1,4 a 2,8% de CRPS na mediana, concentrado nas caudas.
### [Fala]
Não é um ganho grande. Pelo CRPS, a nota da distribuição prevista, em que menor é melhor, o ganho mediano do aluno sobre o controle é de 1,4 a 2,8%. O 1,4, com os dois braços re-sintonizados, é o conservador. Equivale a reter de 12 a 19% da vantagem do professor. O que sustenta o resultado é o placar, 16 de 20, não a magnitude. E a incerteza do aluno não é confiável em toda parte: a cobertura fica fora da faixa em 10 de 20. Um avanço medido e modesto. Resta dizer o que já existia.
### [Se perguntarem]
- **(A70)** Qual número devo guardar: 2,8 ou 1,4? **R:** Os dois, como faixa, e nunca um sozinho. O 2,8% vem dos hiperparâmetros herdados do benchmark. Quando re-sintonizei os dois braços em separado, o placar ficou em 16 de 20 e a magnitude caiu pela metade: ganho mediano de 1,4% e retenção mediana de 0,19 para 0,12. A ponta de baixo é a estimativa conservadora. Se pedirem a média, a retenção média re-sintonizada é menos 0,02, puxada pelas derrotas. *Âncora: cap. 6, seção 6.4.*
- **(A76)** De onde vem "concentrado nas caudas"? **R:** Do perfil exploratório, declarado antes, do experimento E3. Numa decisão em que faltar custa nove vezes mais que sobrar, a redução mediana de custo é de cerca de 1% nos quantis centrais e sobe para cerca de 8% nas caudas. O limite: o E3 não é uma evidência independente do CRPS. Por construção, esse custo é a perda pinball no nível 0,90, então é o mesmo ganho dito na unidade do problema. *Âncora: cap. 6, seção 6.8.*
- **(A66)** O que é "reter 12 a 19%"? **R:** Retenção é a fração da vantagem de CRPS do professor sobre o controle que o aluno preserva. É uma divisão, e fica instável quando essa vantagem é pequena. Por isso eu concluo pelo sinal, que é a contagem de 16 em 20, e pela mediana, e não pela média. *Âncora: cap. 6, seção 6.4.*
### [Cuidado]
- Não diga "o aluno melhora 2,8%". Diga "ganho mediano de 1,4 a 2,8% de CRPS, com o 1,4 como estimativa conservadora".
- Não diga "o aluno fica perto do professor". Diga "o aluno retém de 12 a 19% da vantagem do professor, na mediana, e a cobertura dele fica fora da faixa em 10 de 20".

## c10 · c10-quadro · L3 · R
### [Tela]
Mesmo quadro. A legenda destaca a segunda linha da coluna "É": um negativo robusto, a média não se transfere, com professor fraco ou forte, em pools de tamanho realista.
### [Fala]
A segunda linha do que o resultado é: um resultado negativo. Destilar só a previsão pontual do professor, a média, não se transfere. A hipótese H1 pedia que o aluno pontual retivesse metade da vantagem em três de cinco datasets, e ele não reteve em nenhum. Nos vinte, vence o controle em só quatro. Chamo de robusto porque testei um professor mais forte, o TabFM, e variei o tamanho do pool de treino, e o negativo ficou. Esse negativo vale para o meu protocolo.
### [Se perguntarem]
- **(A79)** O que quer dizer "professor fraco ou forte"? **R:** É a resposta à objeção de que o professor era fraco. Em california, a vantagem de RMSE do TabFM sobre o controle é quase seis vezes a do TabPFN. Mesmo assim, destilar a média dele não ajuda: só duas de dez células passam o controle. O limite é claro: foi medido num único dataset, e de alvo binarizado. *Âncora: cap. 6, seção 6.3.*
- **(A80)** Jeong e colegas relatam ganho no ponto. Por que aqui não? **R:** A receita deles difere em eixos que eu não repliquei: rotulam com o contexto completo, ampliam com consultas sintéticas e usam professores mais novos. No meu protocolo, a varredura de tamanho de pool mostra um ganho pontual só com poucos dados, em wine_quality com 800 linhas, que some a partir de 2.000. Isso sugere que o ganho pontual é de poucos dados. É uma hipótese que torna os dois resultados compatíveis, não uma demonstração. *Âncora: cap. 6, seção 6.3; cap. 2, seção 2.7.*
### [Cuidado]
- Não diga "a destilação pontual não funciona". Diga "não se transferiu neste protocolo, com este professor, em pools de tamanho realista".
- Não diga "reconciliei com Jeong et al.". Diga "a reconciliação é proposta, não demonstrada".

## c10 · c10-quadro · L4 · R
### [Tela]
Mesmo quadro. A legenda destaca a segunda linha da coluna "Não é": geral, com um professor distribucional, só regressão, 20 datasets, uma GPU.
### [Fala]
O resultado também não é geral. Usei um único professor de distribuições, o TabPFN na versão 2.5. Trabalhei só em regressão, em 20 datasets, numa única placa de vídeo. Cada um desses quatro pontos limita o alcance do que afirmo. Não sei se um professor mais novo retém mais ou menos. Não sei o que acontece em classificação com este desenho. A cena 12 retoma esses limites um a um, com o mesmo peso dos resultados.
### [Se perguntarem]
- **(A91)** Por que o professor é o TabPFN-2.5, se já existia o TabPFN-3? **R:** São duas perguntas diferentes. Sobre o elenco do benchmark, a dissertação diz só que o TabPFN-3 e o TabICLv2, anteriores ao fechamento do elenco, não foram considerados: é limitação do elenco. Sobre o professor da destilação, o motivo está no relatório estendido: a versão 2.5 é a mesma fixada no benchmark, com operação verificada na GPU de 16 GB. Repetir o protocolo com o TabPFN-3 e o 3.5 é o primeiro item de trabalho futuro. *Âncora: cap. 7, seções 7.4 e 7.5; relatório estendido (escolha do professor).*
- **(A60)** Por que só regressão e por que esses 20? **R:** Regressão, porque destilar em classificação já estava feito pelo Pocket FM, e o aberto era a distribuição. Os 20 são os 5 de regressão do benchmark, onde as hipóteses foram pré-registradas, mais 15 da suíte pública OpenML-CTR23, escolhidos por uma regra de tamanho. Os quatro elegíveis que ficaram de fora foram depois medidos: com eles o placar é 17 de 24, e a conclusão não muda. *Âncora: cap. 6, seções 6.1 e 6.10; cap. 7, seção 7.4.*
### [Cuidado]
- Não diga "o TabFM não serve como professor". Diga "o TabFM devolve um número só na regressão; como professor de distribuições a resposta é negativa por arquitetura, e a dispersão do ensemble foi checada num único dataset".

## c10 · c10-quadro · L5 · R
### [Tela]
Mesmo quadro. A legenda destaca a terceira linha da coluna "É": uma regra de quando destilar, com os fracassos reportados, derivada dos mesmos experimentos e ainda sem teste fora deles.
### [Fala]
A terceira linha do que o resultado é: uma regra de quando destilar. Ela junta os fracassos em vez de escondê-los. Antes de destilar, vale conferir se o professor é claramente melhor que o controle, testar uma floresta de quantis em configuração padrão, que custa segundos, e ver se o professor com ensemble menor já resolve a latência. O limite vem na mesma frase: a regra nasceu nos mesmos 20 datasets em que foi medida e não foi testada fora deles.
### [Se perguntarem]
- **(A77)** O "portão de vantagem" é uma regra validada? **R:** Não. O portão é a pré-condição da regra: só vale destilar se a vantagem relativa do professor sobre o controle passar da mediana dos 20 datasets, cerca de 13,6%. Na metade de cima, a retenção é positiva em 10 de 10, e as quatro falhas estão na metade de baixo. Mas a vantagem foi medida no próprio hold-out, que é a versão oráculo. A versão que um praticante calcularia, nas predições fora da dobra, não foi avaliada. É uma descrição do que aconteceu, não uma regra validada. *Âncora: cap. 6, seção 6.9.*
- **(A73)** Por que testar um QRF antes? **R:** O QRF é a floresta de regressão quantílica: lê os quantis dos alvos guardados em cada folha, sem professor nenhum. Em 3 dos 20 datasets ele vence o aluno destilado, e custa segundos. Contra o melhor entre QRF e NGBoost, em configuração padrão, o aluno vence em 17 de 20. Contra a melhor de quatro alternativas sem professor, escolhida por oráculo, vence em 12 de 20, e aí o teste não rejeita. *Âncora: cap. 6, seções 6.7 e 6.9.*
### [Cuidado]
- Não diga "regra validada" nem "a regra diz quando destilar funciona". Diga "regra derivada dos mesmos 20 datasets, sem teste fora da amostra".

## c10 · c10-quadro · L6 · R
### [Tela]
Mesmo quadro. A legenda destaca a terceira linha da coluna "Não é": calibrado por construção. Texto novo da legenda: a cobertura fica dentro de ±5 p.p. em 10 de 20; um passo conformal a aproximou do nominal num piloto de 5 datasets.
### [Fala]
O aluno também não sai calibrado por construção. Cobertura é a fração dos valores observados que cai dentro do intervalo previsto. No intervalo de 80%, o critério registrado pedia ficar entre 75 e 85%. O aluno cumpre isso em 10 de 20 datasets. O que aproximou a cobertura do nominal foi um passo de calibração no estilo conformal, feito por fora do modelo, num piloto de 5 datasets. Piloto não confirma hipótese, e a combinação nos 20 não foi medida.
### [Se perguntarem]
- **(A98)** Se o passo conformal conserta a cobertura, para que o professor? **R:** No piloto de 5 datasets, o passo aproximou a cobertura do nominal em 5 de 5 no aluno e em 3 de 5 no controle, com o CRPS essencialmente inalterado. Ou seja, corrigida a cobertura dos dois, a vantagem de CRPS do aluno continua. A leitura da dissertação é que destilar e conformalizar são complementares. O limite: é um piloto, e eu não comparei com aplicar o passo sobre o próprio professor nem sobre um QRF. *Âncora: cap. 6, seção 6.6; cap. 7, seção 7.5.*
- **(N56)** Então por que a H2 não é dada como confirmada? **R:** Porque a H2 registrada pedia cobertura do aluno puro, sem reparo, e isso só vale em 10 de 20. O passo no estilo conformal veio depois, como piloto em 5 datasets. Um piloto não muda o veredito de uma hipótese registrada. *Âncora: cap. 6, seções 6.2 e 6.6.*
### [Cuidado]
- Não diga "o aluno é calibrado" nem "o conformal garante a cobertura". Diga "um passo de calibração no estilo conformal aproximou a cobertura do nominal, em piloto de 5 datasets". Não atribua ao piloto a garantia formal do método padrão: o código aplica uma correção por nível de quantil, sem o termo n+1.
- A tela diz "passo conformal"; na fala, o campo se chama "predição conformal". São o mesmo assunto.

## c10 · c10-quadro · L7 · R
### [Tela]
Mesmo quadro. A legenda destaca a última linha da coluna "Não é": livre para uso comercial. Texto novo da legenda: os professores têm licença não comercial, e a do TabPFN veda treinar com as suas saídas um modelo "competitivo" (cláusula: cap. 7, seção 7.4).
### [Fala]
Por fim, o aluno não é livre para uso comercial. Os pesos dos dois foundation models, o TabPFN-2.5 e o TabFM, têm licença não comercial. A dissertação diz isso e registra uma cláusula a mais na licença do TabPFN: ela veda usar as saídas para treinar ou destilar um modelo competitivo com ele. O aluno é resultado de pesquisa; levá-lo à produção exige rever esses termos.
### [Se perguntarem]
- **(A90)** A destilação da dissertação viola a licença do TabPFN? **R:** A licença é não comercial e permite teste, avaliação e pesquisa sem ganho comercial, e este trabalho é isso. Ela tem também uma cláusula que proíbe usar as saídas para treinar, afinar ou destilar um modelo competitivo com o TabPFN-2.5. Eu não decido o que é competitivo: isso cabe ao licenciante. O que posso dizer é o que medi: na mediana, o aluno retém de 12 a 19% da vantagem do professor, com a cobertura fora da faixa em 10 de 20, e num dataset, o pumadyn32nh, ele o iguala. A dissertação não discute a interpretação jurídica, e isto não é parecer jurídico. *Âncora: cap. 7, seção 7.4; cap. 5, seção 5.5 ("não comercial"); relatório estendido, apêndice (texto das cláusulas, conferido na fonte em 23/11/2026).*
### [Cuidado]
- Não diga "a licença permite destilar para pesquisa". Diga "a licença permite uso não comercial de pesquisa; a cláusula do modelo competitivo é uma restrição adicional, e a qualificação cabe ao licenciante".
- Se citar a cláusula do "competitivo", diga de onde ela vem: "a dissertação a registra nas limitações; o texto integral está no relatório estendido".

## c10 · c10-novidade · P
### [Tela]
Tabela "O que já existia, e o que é novo aqui". Pocket FM (maio de 2026): destila foundation models em alunos GBDT e MLP, só classificação, 153 datasets, 96,5% da AUC numa configuração, 38 a 860 vezes mais rápido, adota a rotulagem OOF. Jeong et al. (outubro de 2026): regressão, só alvos pontuais, RMSE. Prior Labs: motor comercial fechado. Esta dissertação: regressão distribucional (CRPS e cobertura), fronteira de três estratégias de serviço, TabFM testado como professor. Rodapé: não reivindica a primeira destilação de FM tabular; buscas datadas de julho a novembro de 2026. Etiqueta nova: [cap. 2, seção 2.7 · 7.1].
### [Fala]
Destilar um foundation model tabular num aluno rápido não é ideia minha. O Pocket FM fez isso em maio de 2026, em classificação, e dele adotei a rotulagem fora da dobra. Jeong e colegas, em outubro, chegaram à regressão, só com o alvo pontual. O aberto, até a minha última busca, em novembro, era medir a distribuição contra um controle. Não reivindico a primeira destilação. A próxima cena confere o que escrevi antes de medir.
### [Se perguntarem]
- **(A84)** Então o que exatamente é novo? **R:** Três medições. A destilação da distribuição preditiva em regressão, com 19 quantis, um controle treinado nos rótulos e avaliação por CRPS e cobertura. A fronteira que compara, nos mesmos dados, destilar, comprimir o contexto e encolher o ensemble. E o TabFM testado como professor de distribuições, onde a resposta é negativa por arquitetura. Não há mecanismo novo: a novidade é a composição das peças, medida sob protocolo uniforme. *Âncora: cap. 2, seções 2.7 e 2.8; cap. 1, seção 1.4.*
- **(N66)** Jeong et al. saíram em 1º de outubro. Os seus experimentos já estavam concluídos? **R:** O núcleo, sim. O pré-registro é de 15 de julho, e as três hipóteses e os 20 datasets estavam fechados em 20 de julho, como mostra o histórico do repositório. Depois de 1º de outubro vieram experimentos complementares: os baselines clássicos, a utilidade de decisão, as ablações e a re-sintonia dos 20, que terminou em 17 de novembro. A forma correta é: o trabalho deles é contemporâneo e posterior ao núcleo da destilação. E eles tratam só do alvo pontual, que no meu protocolo é o resultado negativo. *Âncora: cap. 2, seção 2.7; relatório estendido (cronologia); histórico do repositório.*
- **(A84)** O 96,5% do Pocket FM é uma média? Dá para comparar com os seus 12 a 19%? **R:** Não é média: segundo a dissertação, é a retenção de AUC numa configuração específica, em classificação. Os meus 12 a 19% são outra grandeza: a fração da vantagem de CRPS do professor sobre um controle, em regressão, e vêm com a cobertura do aluno fora da faixa em 10 de 20. Não são comparáveis. Eu não reli o artigo deles para esta defesa; repito o que a dissertação atribui a eles. *Âncora: cap. 2, seção 2.7.*
- **(A84)** Já não se destilava incerteza antes, fora dos foundation models? **R:** Sim, e a dissertação cita essa linhagem: distribuições de ensembles e de preditivas bayesianas desde 2015, e, em dados tabulares, a incerteza de um ensemble profundo avaliada por CRPS e cobertura. Nesses trabalhos os professores têm pesos ou membros acessíveis e os alunos são redes. O que faltava era a composição: um foundation model tabular como professor, um aluno de árvores e um controle treinado por pinball. *Âncora: cap. 2, seção 2.7.*
### [Cuidado]
- Não diga "primeira destilação de foundation model tabular". Diga "não reivindico a primeira destilação; o aberto era a regressão distribucional".
- Não diga "todos os meus experimentos estavam concluídos antes de Jeong et al.". Diga "o núcleo da destilação, H1 a H3 nos 20 datasets, estava concluído desde julho".
- Não diga "ninguém fez isso". Diga "nenhum trabalho encontrado nas buscas datadas, a última em 23 de novembro de 2026".
- Não diga "o Pocket FM retém 96,5% em média". Diga "96,5% da AUC numa configuração".

---

# Cena 11: O quadro de hipóteses

> Tempo do caminho principal: 1,5 min · 3 paradas principais · 6 de reserva
> Ideia da cena em uma frase: tudo o que foi afirmado antes de medir aparece num quadro só, com o veredito de cada linha e com os negativos no mesmo destaque dos positivos.
> De onde venho e para onde vou: venho da cena 10, que pôs a destilação no tamanho certo, e vou para a cena 12, que diz o que o trabalho não pode afirmar.

## c11 · c11-cap · P
### [Tela]
Cartela da cena: "CENA 11 · O quadro de hipóteses · O que foi afirmado antes, e o que aconteceu?". Não há números na tela.
### [Fala]
Um resultado só vale como teste se a aposta foi escrita antes; senão, eu escolheria depois o critério que me favorece. Pré-registro é escrever e datar a hipótese e o critério de decisão antes de rodar. Esta cena junta num quadro as treze hipóteses e análises, com o que afirmei e o que aconteceu. Vou direto ao placar.
### [Se perguntarem]
- **(N67)** As treze linhas foram todas pré-registradas? **R:** Não, e eu digo o grau de cada uma. H1, H2 e H3 foram pré-registradas em 15 de julho, antes de qualquer execução. As quatro hipóteses de complementaridade, em 22 de outubro, antes de rodar. O E3 foi registrado antes de qualquer leitura. O E1 foi registrado com a execução já iniciada. O E2 é análise registrada, sem carimbo de tempo independente. O teste de sinal e a hipótese do log foram fixados na leitura intermediária, depois de ver 15 datasets. A re-sintonia foi registrada em parte. *Âncora: cap. 6, seção 6.2 (coluna "antes da leitura?" da tabela de hipóteses); cap. 5, seção 5.4; cap. 4, seção 4.5.*
### [Cuidado]
- Não diga "todas as hipóteses foram pré-registradas". Diga "afirmado antes vale em graus, e eu digo o grau de cada linha".

## c11 · c11-quadro · L1 · R
### [Tela]
O quadro de treze linhas começa a aparecer. Cada linha tem o código, um selo (confirmada, refutada, não confirmada ou instrumento), uma frase de resultado e a cena de origem. A legenda anuncia: treze hipóteses e análises; primeiro, as três da destilação (H1, H2 e H3).
### [Fala]
O quadro tem treze linhas, e ele é uma montagem desta apresentação. Na dissertação, as linhas estão em três lugares: a tabela de hipóteses da destilação, com oito, a análise por instância, com quatro, e o experimento E2, com uma. Cada linha traz o que foi afirmado antes e o veredito. As linhas não têm todas o mesmo grau de registro, e isso eu digo quando perguntarem. Começo pelas três hipóteses da destilação, escritas em 15 de julho de 2026.
### [Se perguntarem]
- **(N67)** O que muda entre "pré-registro" e "análise registrada"? **R:** No pré-registro, hipótese e critério foram escritos e datados antes de rodar. A análise registrada fica um degrau abaixo: o desenho foi escrito antes de ler o resultado, mas sem carimbo de tempo independente que prove a ordem. É o caso do E2, e a dissertação usa esse rótulo de propósito. As datas que tenho são as do histórico do repositório. *Âncora: cap. 5, seção 5.4; cap. 6, seção 6.2.*
- **(A85)** Por que treze, se a tabela da dissertação tem oito? **R:** Porque o quadro soma três fontes: as oito linhas da tabela de hipóteses da destilação, as quatro hipóteses de complementaridade por instância e a hipótese do E2, estas duas dadas em prosa. A soma é do filme. Cada veredito, um a um, está na dissertação. *Âncora: cap. 6, seção 6.2; cap. 4, seção 4.5; cap. 5, seção 5.4.*

## c11 · c11-quadro · L2 · R
### [Tela]
Quadro com as quatro primeiras linhas acesas. H1 (ponto): refutada, 0 de 5; vence o controle em 4 de 20. H2 (distribuição): não confirmada como conjunção, CRPS sim (16/20), cobertura não (10/20). H3 (Pareto): não confirmada como registrada, dominância só em year, a 169 µs. Teste de sinal: instrumento, p ≈ 0,019 sequencial, fixado na leitura interina.
### [Fala]
A H1 dizia que o aluno pontual reteria metade da vantagem do professor em três de cinco datasets. Não reteve em nenhum: refutada. A H2 pedia duas coisas juntas: vencer o controle em CRPS, o que vale em 16 de 20, e ter cobertura a até cinco pontos do nominal, o que só vale em 10 de 20. Não confirmada como conjunção. A H3 previa uma faixa de latência em que o aluno dominaria o professor comprimido: não confirmada como registrada. O teste de sinal não é hipótese. É o instrumento que julga o 16 de 20.
### [Se perguntarem]
- **(N55)** A H1 e a H2 do pré-registro são exatamente as da tabela? **R:** A tabela resume. No documento de pré-registro, a H1 pede reter pelo menos 50% da diferença em pelo menos três dos cinco datasets, com latência de até 10 microssegundos por linha. A H2 fala em cobertura dos intervalos de 80 e de 90% a até cinco pontos do nominal. A tabela da dissertação traz as duas cláusulas: a de latência da H1 e os dois níveis da H2. O 10 de 20 é do intervalo de 80%; o de 90%, medido só nos cinco centrais, fica na faixa em 2 de 5. A H1 caiu já na retenção, então a cláusula de latência não decidiu. *Âncora: cap. 6, seções 6.2 e 6.4; `docs/desenho-experimental-destilacao.md`.*
- **(A85)** A H3 tem um "refutada em kin8nm" dentro de um veredito "não confirmada". Qual vale? **R:** O veredito é sobre a hipótese como registrada, que dizia existir uma faixa. O aluno só domina em year_prediction, e a 169 microssegundos por linha, acima da faixa registrada de até cerca de 100. Dentro da faixa, ele é apenas não dominado, e só no california de alvo binarizado. O kin8nm é o caso em que a hipótese é contrariada: ali o professor com um único membro já serve na latência do aluno, com CRPS melhor. *Âncora: cap. 6, seções 6.2 e 6.5.*
- **(A67)** Por que o p é "sequencial"? **R:** Porque olhei os dados no meio do caminho, com 15 datasets, e depois completei para 20. Olhar duas vezes dá duas chances de acertar por acaso. Tratei o procedimento como um desenho de dois estágios, e o p do resultado final passa de 0,006 para 0,0189. É esse que eu cito. *Âncora: cap. 6, seção 6.2.*
### [Cuidado]
- Não diga "H2 refutada". Diga "H2 não confirmada como conjunção: a parte do CRPS vale, a da cobertura não".
- Não diga "hipótese pré-registrada com p de 0,019" para o teste de sinal. Diga "instrumento fixado na leitura intermediária, com a correção sequencial".

## c11 · c11-quadro · L3 · R
### [Tela]
Quadro com mais três linhas acesas. Cauda pesada (log): refutada, não recupera as falhas em alvos de preço. E1 (clássicos): confirmada, 17/20 contra o melhor de QRF e NGBoost. E3 (utilidade): confirmada, custo ≤ controle em 18/20, τ = 0,90.
### [Fala]
Três linhas agora. A primeira era uma aposta de conserto: refazer tudo com o logaritmo do alvo recuperaria as falhas em alvos de preço. Não recuperou: no fifa, a retenção foi de menos 1,29 para menos 1,69. Refutada. O E1 compara o aluno com dois métodos clássicos que dão distribuição sem professor, o QRF e o NGBoost. O aluno vence o melhor deles em 17 de 20: confirmada. O E3 mede o custo de uma decisão em que faltar custa nove vezes mais que sobrar: custo menor ou igual em 18 de 20. Confirmada.
### [Se perguntarem]
- **(A73)** O 17 de 20 quer dizer que o aluno vence qualquer alternativa sem professor? **R:** Não. O 17 de 20 é contra o melhor entre QRF e NGBoost, os dois em configuração padrão, que é a pergunta registrada. Contra a melhor de quatro alternativas sem professor, escolhida dataset a dataset por um oráculo, o aluno vence em 12 de 20, com p de 0,25: o teste não rejeita. Eu reporto as duas contas. *Âncora: cap. 6, seção 6.7.*
- **(A76)** O E3 é uma segunda evidência a favor do aluno? **R:** Não é independente. O custo esperado dessa decisão, no nível 0,90, é por construção a perda pinball nesse nível, e o CRPS é a média das pinballs em todos os níveis. O E3 reexpressa o mesmo ganho como custo de decisão, na unidade do alvo. A dissertação diz isso com essas palavras. *Âncora: cap. 6, seção 6.8.*
- **(A85)** Por que a hipótese do log entra como refutada e não como não confirmada? **R:** Porque o critério foi aplicado e os dados foram contra: a retenção no fifa piorou no espaço transformado, e os dois controles andaram em direções opostas. Essa hipótese foi fixada na leitura intermediária, antes da ablação, e não no pré-registro de julho. *Âncora: cap. 6, seção 6.2.*

## c11 · c11-quadro · L4 · R
### [Tela]
Quadro com mais duas linhas acesas. Re-sintonia (piso): refutada, piso refutado: sinal mantido, magnitude 0,19 → 0,12. H-W1 (E2): confirmada, e cedo: w ≥ 0,9.
### [Fala]
A linha da re-sintonia dizia que os hiperparâmetros herdados davam um piso para a retenção: ajustando melhor, ela só subiria. Não foi assim. A retenção sobe ou se mantém em 9 datasets e cai em 11, e a mediana vai de 0,19 para 0,12. O piso foi refutado, mas o sinal se manteve: 16 de 20. A H-W1 é do experimento E2, que pondera acurácia e latência. Ela previa um peso a partir do qual "sempre GBDT" passa "sempre foundation model". Confirmada, e a virada vem cedo.
### [Se perguntarem]
- **(A57)** O que quer dizer "e cedo: w ≥ 0,9"? **R:** O w é o peso da acurácia no regret ponderado; o resto vai para a latência. Pela mediana, "sempre foundation model" só é a melhor política para w a partir de 0,9, na grade de 0,1. Ou seja, basta de 10 a 20% do peso na latência para a recomendação virar. Essa faixa é propriedade da normalização por ranks e da grade: com normalização min-max, em grade mais fina, ela vai para 20 a 35%, na mesma direção. *Âncora: cap. 5, seção 5.4; cap. 7, seção 7.4.*
- **(A70)** Se o piso foi refutado, o resultado principal fica de pé? **R:** O placar fica: 16 de 20 com os dois braços re-sintonizados. O que muda é a magnitude, que cai pela metade: ganho mediano de CRPS de 2,8 para 1,4%. Por isso eu cito a faixa de 1,4 a 2,8%, com a ponta de baixo como estimativa conservadora. *Âncora: cap. 6, seção 6.4.*
### [Cuidado]
- Não diga "a re-sintonia confirmou o resultado". Diga "a re-sintonia manteve o sinal e reduziu a magnitude; a afirmação de piso foi refutada".
- O E2 é "análise registrada", não "pré-registro".

## c11 · c11-quadro · L5 · R
### [Tela]
Quadro completo, com as quatro últimas linhas. H-C1 (concordância): confirmada, 0,950 e 0,936, acima do critério de 0,85. H-C2 (margem baixa): refutada, sem maioria significativa. H-C3 (minoritária): refutada, sem maioria significativa (p = 0,055 para o TabFM). H-C4 (encolhe com o pool): refutada, ρ ≥ 0 (+0,14 e +0,26).
### [Fala]
As quatro últimas linhas são da análise por instância, que compara linha a linha um foundation model com o XGBoost. A primeira dizia que os dois concordariam na grande maioria das linhas. Confirmada: concordância mediana de 0,950 com o TabPFN e de 0,936 com o TabFM, acima do critério de 0,85. As outras três tentavam explicar onde o foundation model ganha: onde o XGBoost está inseguro, na classe minoritária, e menos quando há mais dados. As três foram refutadas pelos critérios registrados, e nenhum teste rejeita na direção oposta.
### [Se perguntarem]
- **(A85)** Por que essas três são "refutadas", se nenhum teste mostra o contrário? **R:** Porque o registro de 22 de outubro definia assim: "refutada se não houver maioria significativa", para a H-C2 e a H-C3, e "refutada se ρ ≥ 0", para a H-C4. Apliquei o critério, e as três foram refutadas: nenhuma maioria significativa nas duas primeiras, e ρ de +0,14 e +0,26 na H-C4. Refutada pelo critério registrado não é "provou-se o contrário": nenhum teste rejeita na direção oposta. Na H-C4, os dados não mostram a vantagem encolhendo com o tamanho, e também não mostram crescendo. *Âncora: cap. 4, seção 4.5; `docs/desenho-analise-complementaridade.md`.*
- **(A44)** O p de 0,055 da H-C3 não está quase lá? **R:** Está perto do corte, e por isso o texto o chama de marginal e não conclusivo. A hipótese vale em 6 de 10 datasets binários para o TabPFN e em 8 de 10 para o TabFM. Há um caso extremo, o amazon_employee, mas ele não se generaliza. Eu não leio um p de 0,055 como confirmação. *Âncora: cap. 4, seção 4.5.*

## c11 · c11-quadro · L6 · R
### [Fala]
Mesma tela; sigo.

## c11 · c11-conta · P
### [Tela]
Título: "Os negativos aparecem com o mesmo destaque dos positivos". Contador somado por cor das próprias linhas do quadro: 4 confirmadas, 6 refutadas, 2 não confirmadas. Rodapé: o teste de sinal entra como instrumento, sem selo. Etiqueta [8.1].
### [Fala]
Quatro confirmadas, seis refutadas, duas não confirmadas e um instrumento. Refutada: o critério registrado foi aplicado e a hipótese não o cumpriu, como na H1 e nas três de mecanismo. Não confirmada: só uma parte se sustenta. A H2 pedia CRPS e cobertura juntos: o CRPS vale em 16 de 20, a cobertura em 10. Falta um cuidado estatístico.
### [Se perguntarem]
- **(A85)** Qual é a diferença entre "refutada" e "não confirmada"? **R:** Refutada: o critério registrado foi aplicado e a hipótese não o cumpriu. São seis: a H1, a hipótese do log, o piso da re-sintonia e as três de mecanismo, H-C2 a H-C4. Na H1, o aluno pontual deveria reter metade da vantagem em três de cinco datasets, e não reteve em nenhum. Nas três de mecanismo, o registro definia a refutação como ausência de maioria significativa ou ρ ≥ 0; ali, refutada não quer dizer "provou-se o contrário", porque nenhum teste rejeita na direção oposta. Não confirmada: o critério não foi atingido, mas uma parte se sustenta, como na H2, ou a hipótese vale em parte, como na H3. São só essas duas, as da destilação. A dissertação aplica os dois termos linha a linha, sem uma definição geral: a regra que acabo de dizer é a minha leitura de como o texto os usa. *Âncora: cap. 6, seção 6.2; cap. 4, seção 4.5; a definição geral é convenção desta apresentação.*
- **(A85)** Quais são as quatro confirmadas? **R:** O E1, com 17 de 20 contra o melhor de QRF e NGBoost. O E3, com custo menor ou igual em 18 de 20. A H-W1, do experimento E2: o cruzamento existe e vem cedo. E a H-C1: concordância de 0,950 e 0,936, acima do critério de 0,85. O teste de sinal fica fora da soma porque não é hipótese: é o instrumento que julga o 16 de 20, com p de cerca de 0,019 depois da correção sequencial. *Âncora: cap. 6, seção 6.2; cap. 5, seção 5.4; cap. 4, seção 4.5.*
- **(N67)** As treze linhas têm o mesmo estatuto de registro? **R:** Não. H1 a H3 e as quatro de complementaridade foram pré-registradas antes de rodar. O E3 foi registrado antes de qualquer leitura, e o E1 com a execução já iniciada. O E2 é análise registrada. O teste de sinal e a hipótese do log foram fixados na leitura intermediária, e a re-sintonia foi registrada em parte. A tabela da dissertação traz isso numa coluna própria; o quadro do filme não. *Âncora: cap. 6, seção 6.2.*
### [Cuidado]
- Não diga "refutada" como se fosse "provou-se o contrário" nas três de mecanismo. Diga "refutadas pelos critérios registrados; nenhum teste rejeita na direção oposta".
- Para H-C2 a H-C4, use só "refutadas pelos critérios registrados", o termo da dissertação corrigida e do registro.
- Não diga "a dissertação define refutada e não confirmada". Diga "é a convenção desta apresentação, lida de como o texto aplica os termos".
- Não diga "quatro de treze hipóteses confirmadas" sem lembrar que uma das treze linhas é instrumento. A conta é 4 + 6 + 2 + 1.

## c11 · c11-lim · P
### [Tela]
Texto: "Nenhuma correção de multiplicidade entre experimentos." Abaixo: sob Holm sobre os três testes de sinal principais (retenção, E1 e E3), p ajustados ≈ 0,019 · 0,0026 · 0,0006. Etiqueta [8.1].
### [Fala]
Com vários testes, cresce a chance de algum dar significativo por acaso: é a multiplicidade. Não corrigi entre experimentos, e é uma limitação declarada. Fiz a conta de Holm, que ordena os p-valores, compara o menor com alfa sobre o número de testes, o seguinte com alfa sobre um a menos, e para no primeiro que não passa. Nos três testes de sinal principais, os p ajustados são 0,019, 0,0026 e 0,0006. Com os instrumentos suplementares na família, o principal iria a 0,057. Esse limite abre a próxima cena.
### [Se perguntarem]
- **(A86)** Por que é aceitável não corrigir entre experimentos? **R:** A dissertação não defende que é aceitável: ela declara a ausência de correção como limitação. O que posso oferecer é a conta feita nas duas famílias, com os dois números escritos no texto. A minha leitura, que não é frase da dissertação, é que os três testes principais respondem a perguntas registradas distintas. E há um limite a mais: o E3 não é evidência independente do CRPS, então os três não são três confirmações independentes. *Âncora: cap. 7, seção 7.4 (multiplicidade); cap. 6, seções 6.8 e 6.10.*
- **(A86)** Como sai a conta de Holm nos três testes? **R:** Os p brutos são 0,0189 para a retenção, já com a correção sequencial, 0,0013 para o E1 e 0,0002 para o E3. Ordeno do menor para o maior e comparo o menor com α/3, o seguinte com α/2 e o maior com α; no primeiro que não passasse, eu pararia. Na forma equivalente de p ajustado, o menor vezes três dá 0,0006. O seguinte vezes dois dá 0,0026. O maior vezes um fica em 0,0189. Os três continuam abaixo de 5%. *Âncora: cap. 7, seção 7.4; cap. 6, seções 6.2, 6.7 e 6.8. Contexto da literatura para o método: Holm (1979), que está na bibliografia.*
- **(A86)** De onde vem o 0,057 e quais são os "instrumentos suplementares"? **R:** O 0,057 está na dissertação. A composição da família está no relatório estendido: aos três testes de sinal somam-se um Wilcoxon unilateral, com p de 0,045, e um Fisher pós-hoc, com p de 0,043. Com cinco testes, o p da retenção é multiplicado por três e dá 0,057. Aí o resultado principal deixa de rejeitar a 5%. *Âncora: cap. 6, seção 6.10 e cap. 7, seção 7.4 (o número); relatório estendido (os dois instrumentos).*
- **(A86)** Esse Holm cobre os testes do benchmark também? **R:** Não. Ele cobre só a destilação. Os testes do benchmark e as hipóteses de complementaridade têm os seus próprios controles e não entram nessa família. *Âncora: cap. 3, seção 3.7; cap. 7, seção 7.4.*
### [Cuidado]
- Não diga "tudo sobrevive à correção de multiplicidade". Diga "os três testes de sinal principais se mantêm sob Holm; numa família com os instrumentos suplementares, o principal vai a 0,057".
- Não diga "não corrigir é aceitável porque...". Diga "é uma limitação declarada, e a conta de Holm está feita nas duas famílias".

---

# Cena 12: O que não se pode afirmar

> Tempo do caminho principal: 2,0 min · 4 paradas principais · 6 de reserva
> Ideia da cena em uma frase: os limites do trabalho são ditos com o mesmo peso dos resultados, organizados por três perguntas (o desenho explica o resultado? vale fora daqui? o número mede o conceito?) e pelos limites próprios da destilação.
> De onde venho e para onde vou: venho da cena 11, que fechou com a multiplicidade como primeiro limite declarado, e vou para a cena 13, que responde às perguntas difíceis da banca.

## c12 · c12-cap · P
### [Tela]
Cartela da cena: "CENA 12 · O que este trabalho não pode afirmar · As limitações, com o mesmo peso dos resultados." Não há números na tela.
### [Fala]
Um resultado só se entende junto com o que ele não autoriza. Organizo os limites por três perguntas clássicas. Validade interna: algo no desenho explica o resultado no lugar do modelo? Externa: vale fora destes dados, desta máquina e destas versões? De construto: o número mede o conceito que eu digo? Começo pela interna.
### [Se perguntarem]
- **(A87)** De onde vêm esses três tipos de validade? A dissertação os define? **R:** Não define nem usa esses rótulos. A conclusão organiza as limitações em seis temas: poucos conjuntos e baixo poder, latência por *proxy*, protocolo não aninhado, um professor só, licenças e desvios do registro. Os três tipos de validade são a forma como eu as apresento. As definições que eu dou são contexto da literatura, não resultado meu: é a tipologia de Shadish, Cook e Campbell, de 2002, que não está na bibliografia da dissertação. *Âncora: cap. 7, seção 7.4; cap. 3, seção 3.9. Contexto da literatura: Shadish, Cook e Campbell (2002), Experimental and Quasi-Experimental Designs for Generalized Causal Inference, Houghton Mifflin; referência conferida na página da editora em 07/12/2026.*
- **(A87)** A tipologia não tem quatro tipos? **R:** Tem: a quarta é a validade de conclusão estatística, que pergunta se a inferência feita pelos testes está correta. A dissertação não usa esse rótulo. A minha leitura, que não é frase da dissertação, é que o rótulo "multiplicidade" da conclusão, e o poder baixo com 10, 3 e 5 datasets por tarefa, cabem nesse quarto tipo. A multiplicidade eu já tratei no fim da cena anterior. *Âncora: cap. 7, seção 7.4; contexto da literatura: Shadish, Cook e Campbell (2002).*
### [Cuidado]
- Não diga "a dissertação define validade interna como...". Diga "a dissertação organiza as limitações por tema; os três tipos de validade são a minha forma de apresentá-las, com a definição da literatura".

## c12 · c12-int · P
### [Tela]
Título "Internas". Itens: seleção não aninhada, só o hold-out é reportado · orçamentos de busca desiguais por desenho · telco: 0,8233 contra 0,8515, idiossincrasia que penaliza só o TabFM · critérios bayesianos fixados depois do início da análise · alvo de regressão das redes não padronizado (padronizar melhora 17 de 25 células). Etiqueta [8.2].
### [Fala]
Num exemplo inventado: se um modelo tem cem tentativas e outro tem dez, o primeiro pode vencer pela busca, não pelo método. No meu desenho, as árvores tiveram 100 tentativas e as redes 25, com a diferença de custo medida e declarada. A busca não é refeita em cada dobra; só reporto o hold-out, os 20% que nada viu. E no telco um detalhe de pré-processamento penaliza só o TabFM. Agora, a externa.
### [Se perguntarem]
- **(N68)** As limitações internas da tela são todas as da dissertação? **R:** Não todas. A conclusão lista ainda o checkpoint de classificação do TabPFN afinado em dados reais, que o filme trata numa tela própria logo adiante. E o capítulo de metodologia tem uma lista de quinze limitações de desenho, apresentadas antes dos capítulos de resultado. Sobre o alvo das redes: padronizar o alvo de regressão melhora o RMSE em 17 de 25 células, em geral menos de 2%, então as redes de regressão estão um pouco subestimadas. *Âncora: cap. 7, seção 7.4; cap. 3, seção 3.9.*
- **(N68)** O que quer dizer "critérios bayesianos fixados depois do início da análise"? **R:** No teste bayesiano de equivalência, o raio da região de equivalência prática, a ROPE, de mais ou menos 0,01 de AUC, e os dois cortes de decisão foram fixados quando a análise dos resultados já tinha começado. Não foram pré-registrados. Por isso eles aparecem com uma varredura de sensibilidade: com raio de 0,005, 0,01 e 0,02, o critério leniente dá 2, 8 e 10 equivalentes, e o estrito, 0, 3 e 5. *Âncora: cap. 3, seção 3.9; cap. 4, seção 4.1.*
- **(A87)** Qual é o exemplo mais claro de ameaça à validade interna? **R:** O orçamento desigual. A premissa era que uma tentativa de rede custaria umas quatro vezes mais; medida depois, custou de 26 a 57 vezes mais, conforme a mediana tomada. Em tempo de busca, o viés residual favorece as redes, e mesmo assim elas não vencem. Em número de configurações testadas, as árvores tiveram quatro vezes mais; essa última frase é a minha leitura direta de 100 contra 25. *Âncora: cap. 3, seções 3.4 e 3.9.*
- **(N68)** O telco não muda alguma conclusão? **R:** Ele pesa em dois lugares. A coluna TotalCharges chega como texto e vira uma categórica com 6.531 níveis. Com a coluna numérica, os outros modelos mudam entre menos 0,003 e mais 0,006 de AUC, e só o TabFM sobe, de 0,8233, o último, para 0,8515, o melhor do dataset. Isso afeta o pior caso da política "sempre TabFM" e a análise por instância do telco, que não foi refeita. *Âncora: cap. 3, seção 3.9; cap. 7, seção 7.4.*
### [Cuidado]
- Não diga "os orçamentos foram equalizados" nem "a comparação é justa por construção". Diga "orçamentos assimétricos por desenho, com a diferença de custo medida e declarada".
- Não diga "a validação cruzada mostrou". Diga "todo número reportado vem do hold-out".

## c12 · c12-ext · P
### [Tela]
Título "Externas". Itens: 18 datasets (20 de regressão na destilação), até 100.000 amostras, uma GPU de 16 GB, versões fixadas · 10 / 3 / 5 por tarefa: poder baixo por construção · TabICLv2 e TabPFN-3, anteriores ao fechamento do elenco, não considerados; TabPFN-3.5, posterior, não avaliado. Etiqueta [8.2].
### [Fala]
Validade externa é a pergunta de quem vai usar. O meu regime: 18 datasets do OpenML, até 100 mil amostras, uma GPU de 16 GB e versões fixadas. Com 10 datasets binários, 3 multiclasse e 5 de regressão, os testes têm pouco poder: pouca chance de detectar uma diferença que existe. O TabICLv2 e o TabPFN-3 já existiam quando fechei o elenco e não foram considerados. Falta a destilação.
### [Se perguntarem]
- **(A91)** Por que o TabPFN-3 e o TabICLv2 ficaram fora? **R:** O elenco foi fechado em 13 de julho de 2026. O TabPFN-3 saiu em maio, e o TabICLv2 também é anterior. Os dois não foram considerados quando o elenco foi ampliado. A dissertação chama isso de limitação do elenco, não de efeito de data, e não dá outro motivo. Só o TabPFN-3.5 é posterior e fica fora por data. *Âncora: cap. 7, seção 7.4; cap. 3, seção 3.9; cap. 2, seção 2.7.*
- **(A91)** E o professor da destilação, por que o 2.5? **R:** É outra pergunta. O motivo está no relatório estendido: a versão 2.5 é a mesma fixada no benchmark, com operação verificada na GPU de 16 GB. Eu não sei se um professor mais novo retém mais: isso não foi medido. Repetir o protocolo com o TabPFN-3 e o 3.5 é o primeiro item de trabalho futuro. *Âncora: cap. 7, seção 7.5; relatório estendido (escolha do professor).*
- **(A96)** Por que estes 18 datasets e não um benchmark padrão como o TabArena? **R:** A dissertação diz que a lacuna não é de largura: o TabArena cobre mais datasets. O que busquei foi profundidade por célula, com seleção separada da medição, ajuste uniforme, inferência frequentista e bayesiana e custo medido no mesmo protocolo, incluindo os modelos de 2026 e as KANs. Os 18 cobrem as três tarefas, tamanhos de cerca de mil a 581 mil linhas, dados numéricos, mistos e um categórico de alta cardinalidade, e desbalanceamento de 1 para 1 até cerca de 16 para 1 nas binárias, e de 103 para 1 no covertype. A dissertação não discute por que não rodar o protocolo sobre a seleção do TabArena; é uma limitação de validade externa. *Âncora: cap. 3, seção 3.2; cap. 2, seção 2.7; cap. 7, seções 7.4 e 7.5.*
- **(A87)** Quanto é "poder baixo por construção"? **R:** Um exemplo: com 5 datasets de regressão, o Wilcoxon bilateral não consegue dar p menor que 0,0625, então nenhuma diferença em regressão pode ser significativa a 5% por esse teste. A multiclasse, com 3 datasets, é só descritiva. A mitigação é não declarar um vencedor único e apoiar as equivalências na análise bayesiana. *Âncora: cap. 3, seção 3.9.*
### [Cuidado]
- Não diga "o TabPFN-3 saiu depois do fechamento". Diga "saiu em maio de 2026, antes do fechamento de 13 de julho, e não foi considerado: limitação do elenco".
- Não dê motivo (custo, licença, tempo) para o TabPFN-3 fora do benchmark: a dissertação não dá.

## c12 · c12-cons · R
### [Tela]
Título "De construto". Itens: a faixa de 10 a 20% é da normalização por ranks e da grade de 0,1 · latência medida num dataset de referência · sensibilidade a hardware não medida. Etiqueta [8.2].
### [Fala]
Validade de construto pergunta se o número mede o conceito. O exemplo é a faixa de 10 a 20% do experimento E2: o peso na latência a partir do qual a recomendação vira. Ela é uma propriedade da normalização por postos e da grade de 0,1, não uma medida em microssegundos. Com normalização min-max, em grade mais fina, vai para 20 a 35%, na mesma direção. A latência entra por um dataset de referência, o adult, numa única máquina, declarada (RTX 5080 e Ryzen 7 9800X3D). Passo à destilação.
### [Se perguntarem]
- **(A87)** A latência medida no adult vale para outros dados? **R:** Em parte, verifiquei. Medi também num dataset pequeno e num grande, o credit_g e o cardiovascular_disease. A ordem dos 14 modelos é estável, com correlação de Spearman entre 0,78 e 0,95, e o cruzamento do E2 é idêntico com as três medidas. O que muda são os valores absolutos dos foundation models: o TabPFN vai de 840 a 45.578 microssegundos por linha; no maior, acima de 50 mil linhas de treino, ele tira a média de 4 subamostras de 8 membros. Em outro hardware e em serviço linha a linha, não medi. *Âncora: cap. 3, seção 3.9; cap. 7, seção 7.4.*
- **(A87)** Por que a faixa de 10 a 20% é "de construto" e não um resultado sobre latência? **R:** Porque o número depende de como eu transformo acurácia e latência numa escala comum. Com postos, a virada vem entre 10 e 20% do peso; com min-max, entre 20 e 35%. O que se mantém é a direção: pouco peso na latência já basta para a recomendação mudar. Por isso eu cito a faixa junto com a normalização. *Âncora: cap. 7, seção 7.4; cap. 5, seção 5.4.*
### [Cuidado]
- Não diga "basta 10% de peso na latência" sem a normalização. Diga "pela normalização por postos, na grade de 0,1".

## c12 · c12-dest · P
### [Tela]
Título "Da destilação". Itens: um professor, só regressão · regra sem teste fora da amostra · licenças não comerciais. Etiqueta [8.2].
### [Fala]
A destilação tem limites próprios. Usei um só professor, o TabPFN-2.5, e só regressão. A regra de quando destilar nasceu nos mesmos 20 datasets em que foi medida: não tem teste fora da amostra, isto é, em dados que não ajudaram a construí-la. E os dois foundation models têm licença não comercial: o aluno é resultado de pesquisa; levá-lo à produção exige rever esses termos. Sigo para as perguntas difíceis.
### [Se perguntarem]
- **(A78)** O ganho vem do que o professor sabe ou só de aprender de curvas suaves? **R:** Isso não foi separado, e está escrito nas limitações. Nenhum braço destila de um professor sem pré-treino, então o ganho medido não separa o prior do professor do efeito de regredir em alvos suavizados. O que eu meço é o efeito total de destilar deste professor. A minha leitura de como separar, que não está na dissertação: trocar o professor por um modelo treinado do zero no próprio pool, por exemplo uma floresta de quantis, e manter o mesmo aluno. *Âncora: cap. 6, seção 6.10.*
- **(A60)** "Só regressão, 20 datasets": a escolha dos 20 não favorece o resultado? **R:** Os 20 são os 5 do benchmark, onde as hipóteses foram pré-registradas, mais 15 da suíte OpenML-CTR23. Quatro elegíveis da suíte ficaram de fora, um deles sem justificativa registrada. Medi depois, em cinco partições: com os quatro, o placar é 17 de 24, com p de 0,032; sem os dois que se sobrepõem aos centrais, 16 de 22, com p de 0,026. O veredito não muda. *Âncora: cap. 6, seção 6.1; cap. 7, seção 7.4.*
- **(A79)** E o TabFM como professor de distribuições? **R:** O TabFM devolve um número só na regressão. A dispersão das predições do ensemble dele foi checada como distribuição num único dataset, o california de alvo binarizado: CRPS de 0,524 contra 0,069 do professor, e cobertura de 16,3% no nominal de 80%. É um limite declarado: um dataset só. *Âncora: cap. 6, seção 6.10; cap. 7, seção 7.4.*
- **(A90)** A licença não comercial impede o que exatamente? **R:** A dissertação diz que os dois foundation models têm licença não comercial. Então os resultados valem para pesquisa e avaliação, e servir um aluno destilado comercialmente depende de licença do fornecedor. Há uma cláusula a mais na licença do TabPFN, sobre modelos competitivos, que a dissertação registra nas limitações; eu a trato duas telas adiante. *Âncora: cap. 7, seção 7.4; relatório estendido, apêndice.*
### [Cuidado]
- Não diga "a regra diz quando destilar funciona" nem "regra validada". Diga "regra derivada dos mesmos 20 datasets, sem teste fora da amostra".
- Não diga "o aluno aprende o que o TabPFN sabe". Diga "meço o efeito total de destilar deste professor; prior e suavização não foram separados".

## c12 · c12-prior · R
### [Tela]
Título "O risco que não se elimina: priors cientes de benchmarks". O checkpoint de classificação do TabPFN-2.5 foi afinado em 43 datasets reais, incluindo higgs (e provavelmente cardiovascular_disease) · com o checkpoint só sintético, a AUC muda entre −0,0051 e +0,0002 nos 12 de classificação; em higgs, 0,8113 contra 0,8111 · o regressor é sintético puro. Etiqueta [8.2].
### [Fala]
Há um risco que eu só meço em parte. Num exemplo inventado: um aluno que treinou com as provas antigas tem uma nota que mede também a memória. O checkpoint, os pesos distribuídos, de classificação do TabPFN foi afinado em 43 datasets reais, incluindo o higgs. Com o checkpoint só sintético, a AUC muda entre menos 0,0051 e mais 0,0002. A parte que não se mede é o ajuste difuso de priors aos benchmarks públicos, versão a versão. Por isso concluo por regime, não por célula. Agora, a identidade dos dados.
### [Se perguntarem]
- **(A88)** Por que esse risco não se elimina? **R:** Porque há duas camadas. A primeira eu medi: a troca para o checkpoint sintético nos 12 datasets de classificação, com uma semente, mediana de menos 0,0002, e no higgs o sintético é até melhor, 0,8113 contra 0,8111. A segunda é difusa: equipes que conhecem os benchmarks públicos afinam priors e políticas de inferência ao longo das versões, sem depender de nenhum dataset específico. O hold-out protege contra vazamento dentro do meu trabalho, não contra o do pré-treino. A minha leitura é que só dados que ninguém da comunidade viu eliminariam isso, e um benchmark de datasets públicos não oferece. *Âncora: cap. 3, seção 3.9; cap. 7, seção 7.4.*
- **(A88)** Então não há contaminação? **R:** Não posso dizer isso. Posso dizer que, nestes 12 datasets e com uma semente, o afinamento em dados reais não explica a posição do TabPFN. O cardiovascular_disease entra só por correspondência de nome, não verificada linha a linha, e o TabFM é avaliado pelo que os autores declaram: pré-treino só sintético, num relatório sem revisão por pares. *Âncora: cap. 3, seção 3.9.*
- **(A88)** A destilação está exposta a isso? **R:** Não a essa camada medida: o checkpoint de regressão do TabPFN, que é o professor, é sintético puro. A mitigação geral vale para tudo: conclusões sobre foundation models no nível de regime, e o eixo de custo, que não sofre contaminação, presente em toda conclusão prática. *Âncora: cap. 3, seção 3.9.*
### [Cuidado]
- Não diga "não há contaminação". Diga "a sensibilidade medida é pequena; o risco difuso não se mede e fica declarado".

## c12 · c12-dados · R
### [Tela]
Título "Identidade dos dados e amostra". Itens: dois erros de identidade de datasets herdados (diamonds/kin8nm; "superconduct"/online_news) corrigidos, com todos os números rederivados · helena exclui os dois FMs: os ranks multiclasse deles são médias sobre 2 datasets · o CRPS em grade de 19 quantis superestima o exato em ∼4 a 5%, quase constante (relatório estendido). Etiqueta [8.2].
### [Fala]
Um benchmark só vale se cada nome corresponde aos dados. Achei dois erros de rótulo. O que eu chamava de diamonds era, pelo identificador do OpenML, o kin8nm: descobri em 20 de julho, quando os números dos dois saíram idênticos até a quarta casa. O superconduct era o online_news, achado em 19 de outubro numa auditoria dos 33 identificadores. Os dados executados eram legítimos; só o nome estava errado, e tudo foi rederivado. Resta o risco de erros ainda não descobertos. Sigo para a destilação em detalhe.
### [Se perguntarem]
- **(A89)** Que garantia há de que não existem outros? **R:** Garantia absoluta não há. Há a auditoria de nome, identificador e formato dos 33 identificadores do projeto: os outros 31 conferem. Cada experimento grava um hash SHA-256 do dataset, as configurações são versionadas e cada número remonta a um artefato. E ficou uma regra nova: alvo com até 10 valores distintos em tarefa de regressão gera alerta automático. *Âncora: cap. 3, seção 3.2; `docs/errata-diamonds-kin8nm.md`; `docs/errata-datasets-core-regressao.md`; relatório estendido (ameaça residual).*
- **(A10, A89)** O california de alvo binarizado não é um terceiro erro? Por que foi mantido? **R:** É um terceiro achado, de natureza diferente: o nome está certo, mas a variante carregada é a da suíte de classificação, com o alvo binarizado na mediana. Todos os modelos competem na mesma tarefa, e o RMSE num alvo zero ou um é a raiz do escore de Brier. Mas ele é degenerado para leituras de distribuição. Mantive porque a população de 20 era pré-registrada e tirá-lo depois seria curadoria pós-hoc. Em troca, todo resultado principal da destilação tem a versão sem ele: a retenção vai de 16 de 20 para 15 de 19, e o Wilcoxon unilateral perde o corte de 5%, de 0,045 para 0,067. *Âncora: cap. 3, seção 3.2; cap. 6, seção 6.4; `docs/errata-datasets-core-regressao.md`.*
- **(N69)** Por que não reexecutar com o superconduct e o california de regressão verdadeiros? **R:** Porque seria mudar, depois dos resultados, uma população registrada. O dataset que rodou no lugar do superconduct é legítimo: uma regressão contínua, sob o protocolo inteiro. A errata registra o custo estimado, de um a dois dias para o benchmark de um dataset, e deixa a reexecução como extensão possível. O california contínuo é um dos quatro elegíveis que ficaram fora da destilação, e com os quatro o placar é 17 de 24. *Âncora: `docs/errata-datasets-core-regressao.md`; cap. 6, seção 6.1.*
- **(A82)** O CRPS em grade de 19 quantis superestima o exato. Isso afeta a comparação? **R:** Afeta os valores absolutos, não as comparações. Com 19 níveis, de 5 a 95%, a média sai cerca de 4 a 5% acima do exato, quase igual para professor, aluno e controle, e as comparações são por diferenças e razões. Com 99 níveis, em quatro datasets, sinais e ordenações não mudam. O número de 4 a 5% está no relatório estendido; a dissertação diz que o estimador tem viés de grade e só serve para comparações internas, nunca entre trabalhos. *Âncora: cap. 2, seção 2.4; relatório estendido (validação da grade).*
- **(N01)** Por que manter o helena, se os dois foundation models não rodam nele? **R:** Porque a exclusão reflete um limite nativo dos modelos, no máximo 10 classes, e remover o helena esconderia justamente o tipo de restrição arquitetural que um estudo de decisão prática deve mostrar. O preço está na tela: os postos multiclasse dos dois são médias sobre 2 datasets. *Âncora: cap. 3, seção 3.9.*
### [Cuidado]
- Não diga "três erros de identidade". Diga "dois erros de rótulo e um achado de variante, o california de alvo binarizado".
- Não diga "dados errados". Diga "os dados executados eram legítimos; o rótulo estava errado".
- A expressão "dois erros de identidade" e o 4 a 5% estão no relatório estendido; a dissertação curta fala em "duas notas de identidade" e em "viés de grade".

## c12 · c12-dest2 · R
### [Tela]
Título "Da destilação, em detalhe". Itens: cobertura dentro de ±5 p.p. em só 10 de 20; um passo conformal a aproximou do nominal num piloto de 5 datasets · QRF e NGBoost em configuração padrão ("default forte") · entre os braços mudam o rótulo e a perda · com os instrumentos suplementares na família, o p ajustado da manchete seria 0,057. Etiqueta [8.2].
### [Fala]
Quatro detalhes já vistos na cena 9. Cobertura é a fração dos valores reais dentro do intervalo previsto de 80%. Ela fica a até cinco pontos do nominal em só 10 de 20 datasets, e um passo de calibração no estilo conformal a aproximou do nominal num piloto de 5. Os baselines clássicos rodaram em configuração padrão. Entre aluno e controle mudam o alvo e a perda ao mesmo tempo. E, com os instrumentos suplementares na família, o p ajustado do resultado principal iria a 0,057. Por fim, o uso.
### [Se perguntarem]
- **(A71)** Para que lado a cobertura erra? **R:** O critério registrado pedia cobertura entre 75 e 85% no intervalo de 80%, que vai do quantil 0,10 ao 0,90. Recontando nos artefatos, numa conta que não está na dissertação neste formato: dos 10 datasets fora da faixa, 9 cobrem de menos, com intervalos estreitos demais, e 1 cobre demais. Pelo mesmo critério, o controle fica dentro em 5 de 20 e o professor em 15 de 20. *Âncora: cap. 6, seção 6.4; relatório estendido, cap. 7, seção 7.5.*
- **(A98)** O passo conformal não resolve tudo? **R:** No piloto de 5 datasets, ele aproximou a cobertura do nominal em 5 de 5 no aluno e em 3 de 5 no controle, com o CRPS essencialmente inalterado. É um piloto, e a combinação nos 20 não foi medida. Também não o comparei com aplicar o passo sobre o professor ou sobre um QRF. *Âncora: cap. 6, seção 6.6; cap. 7, seção 7.5.*
- **(A73)** "Default forte" quer dizer que os baselines não foram ajustados? **R:** Sim: QRF e NGBoost rodaram em configuração padrão, não ajustados ao limite. Contra o melhor dos dois, o aluno vence em 17 de 20. Contra a melhor de quatro alternativas sem professor, escolhida por um oráculo dataset a dataset, vence em 12 de 20, e aí o teste não rejeita. *Âncora: cap. 6, seção 6.7.*
- **(A63)** Por que "mudam o rótulo e a perda" é um limite? **R:** Porque o aluno aprende por erro quadrático contra os quantis do professor, e o controle por pinball contra os rótulos reais. Mudam duas coisas juntas, então não sei quanto do ganho vem do alvo e quanto vem da perda. *Âncora: cap. 2, seção 2.4; cap. 6, seção 6.10.*
- **(A86)** De onde vem o 0,057? **R:** O número está na dissertação. Os dois instrumentos suplementares, um Wilcoxon unilateral com p de 0,045 e um Fisher pós-hoc com p de 0,043, estão no relatório estendido. Com cinco testes na família de Holm, o p da retenção é multiplicado por três e vai a 0,057: deixa de rejeitar a 5%. Os três testes de sinal principais, sozinhos, se mantêm. *Âncora: cap. 6, seção 6.10 e cap. 7, seção 7.4 (o número); relatório estendido (os dois instrumentos).*
### [Cuidado]
- Não diga "o conformal fecha a cobertura". Diga "um passo de calibração no estilo conformal aproximou a cobertura do nominal, num piloto de 5 datasets". Não atribua ao piloto a garantia formal do método padrão: o código aplica uma correção por nível de quantil, sem o termo n+1.
- Não diga "tudo sobrevive à correção de multiplicidade". Diga "os três testes de sinal principais se mantêm; numa família com os instrumentos suplementares, o principal vai a 0,057".

## c12 · c12-uso · R
### [Tela]
Título "Do uso e da datação". Itens: pesos não comerciais; a licença do TabPFN veda destilar das suas saídas um modelo "competitivo" (cláusula: cap. 7, seção 7.4) · TabFM v1.0.1, relatório técnico sem revisão por pares · novidade verificada em buscas datadas, de julho a novembro de 2026: o campo se move em ciclos de meses. Etiqueta [8.2].
### [Fala]
Por fim, uso e data. Os pesos são não comerciais, e a dissertação registra uma cláusula a mais na licença do TabPFN: ela veda usar as saídas para destilar um modelo competitivo com ele. O aluno é resultado de pesquisa; levá-lo à produção exige rever esses termos. O TabFM é a versão 1.0.1, com relatório técnico sem revisão por pares. E a novidade foi verificada em buscas datadas, a última em 23 de novembro de 2026: a frase vale com a data. A próxima tela põe essas datas em ordem.
### [Se perguntarem]
- **(A90)** A destilação da dissertação viola a licença do TabPFN? **R:** A licença é não comercial e permite teste, avaliação e pesquisa sem ganho comercial, e este trabalho é isso. Ela também proíbe usar as saídas para treinar, afinar ou destilar um modelo competitivo com o TabPFN-2.5. Quem qualifica "competitivo" é o licenciante, não eu. O que posso dizer é o que medi: na mediana, o aluno retém de 12 a 19% da vantagem do professor, com a cobertura fora da faixa em 10 de 20, e num dataset, o pumadyn32nh, ele o iguala. A dissertação não discute a interpretação jurídica, e isto não é parecer jurídico. *Âncora: cap. 7, seção 7.4 ("não comercial"); relatório estendido, apêndice (texto das cláusulas, conferido na fonte em 23/11/2026).*
- **(N65)** A última busca é de 23 de novembro. E se saiu algo depois? **R:** Então a frase "primeira evidência" precisa ser lida com a data, e é por isso que a ressalva vem junto. O memorando registra até o que derrubaria a alegação: a Prior Labs estender o seu motor de destilação à regressão distribucional. Se algo assim apareceu depois de 23 de novembro, cai o adjetivo, não a medição. A contribuição depende do desenho com controle pareado e dos negativos reportados. *Âncora: relatório estendido (apêndice, cronologia das buscas); `docs/memo-novidade-destilacao.md`. Nenhuma busca nova foi feita depois de 23/11/2026.*
- **(A87)** O TabFM sem revisão por pares compromete os resultados? **R:** Delimita. Tudo o que digo sobre o TabFM vale para a versão 1.0.1 fixada, e não afirmo nada sobre versões futuras. Por isso o trato como replicação, entre laboratórios, do mesmo paradigma do TabPFN, não como um segundo paradigma. É o mesmo critério que aplico aos meus dois relatórios técnicos, também sem revisão. *Âncora: cap. 7, seção 7.4; cap. 3, seção 3.9; cap. 1, seção 1.5.*
### [Cuidado]
- Não diga "a licença permite destilar para pesquisa". Diga "a licença permite uso não comercial de pesquisa; a cláusula do modelo competitivo é uma restrição adicional, e a qualificação cabe ao licenciante".
- Se citar a cláusula do "competitivo", diga de onde ela vem: "a dissertação a registra nas limitações; o texto integral está no relatório estendido".

## c12 · c12-tempo · R
### [Tela]
Título "A linha do tempo do registro", todas as datas de 2026: 13/07 fechamento do elenco · 13 a 20/07 primeiras varreduras de novidade · 15/07 pré-registro de H1 a H3 e dos critérios · 20/07 leitura interina com 15 datasets, teste de sinal fixado, erro diamonds/kin8nm descoberto · fim de setembro, relatório técnico do TabFM · 01/10 Jeong et al., com o núcleo da destilação concluído desde julho · 04/10 Poeta et al. (2024) identificado, correção de reivindicação · 05/10 desenho de E1 e E2 · 14/10 registro de E3 e das ablações · 19/10 errata do online_news e do california binarizado · 22/10 desenho da complementaridade · 05/11 a 23/11 quatro varreduras, a última em 23/11 · 24/11 adendo pós-hoc das normalizações do E2. Rodapé: datas do relatório estendido. Etiqueta [8.2].
### [Fala]
A conduta tem datas, todas de 2026. Em 13 de julho fechei o elenco. Em 15 de julho registrei H1 a H3 e os critérios. Em 20 de julho veio a leitura intermediária, com 15 datasets, que fixou o teste de sinal, e apareceu o erro diamonds e kin8nm. Jeong e colegas saíram em 1º de outubro, com o núcleo da destilação concluído desde julho. A errata do online_news é de 19 de outubro, e a última busca de novidade, de 23 de novembro. Com os limites ditos, passo às perguntas difíceis.
### [Se perguntarem]
- **(N66)** Jeong et al. saíram em 1º de outubro. Os seus experimentos já estavam concluídos? **R:** O núcleo, sim: o pré-registro é de 15 de julho, e as três hipóteses nos 20 datasets estavam fechadas em 20 de julho, como mostra o histórico do repositório. Depois de 1º de outubro vieram experimentos complementares: os baselines clássicos, a utilidade de decisão, as ablações e a re-sintonia dos 20, que terminou em 17 de novembro. O trabalho deles é contemporâneo e posterior ao núcleo, não a todos os experimentos. E eles tratam só do alvo pontual. *Âncora: cap. 2, seção 2.7; relatório estendido (cronologia); histórico do repositório.*
- **(A91)** O TabPFN-3 é anterior ou posterior ao fechamento de 13 de julho? **R:** Anterior: a primeira versão no arXiv é de 13 de maio de 2026, dois meses antes. Por isso a dissertação diz "não considerado, limitação do elenco". Só o TabPFN-3.5, de setembro, é posterior. *Âncora: cap. 7, seção 7.4; cap. 2, seção 2.7; data conferida no arXiv (2605.13986) em 07/12/2026.*
- **(A89)** Como o erro diamonds e kin8nm foi achado? **R:** A extensão da destilação incluiu o kin8nm, e os números saíram idênticos aos do "diamonds" até a quarta casa. Os dois apontavam para o mesmo identificador do OpenML, o 44980, com arquivos idênticos byte a byte. A errata registra também o meu lapso: um dia antes, um tamanho de pool estranho foi notado e aceito como aproximação. A duplicata acabou servindo de teste de reprodutibilidade: o pipeline reproduziu os números exatamente. *Âncora: `docs/errata-diamonds-kin8nm.md`; relatório estendido.*
### [Cuidado]
- Não diga "todos os meus experimentos estavam concluídos antes de Jeong et al.". Diga "o núcleo da destilação, H1 a H3 nos 20 datasets, estava concluído desde julho".
- As datas vêm do relatório estendido e do histórico do repositório; a dissertação curta não traz a linha do tempo.

---

# Cena 13: As perguntas difíceis

> Tempo do caminho principal: 0,5 min · 1 parada principal · 20 de reserva
> Ideia da cena em uma frase: as vinte objeções mais fortes ao trabalho ficam prontas na tela, cada uma com a resposta curta e o limite, e só são abertas se a banca pedir.
> De onde venho e para onde vou: venho da cena 12, que disse o que o trabalho não pode afirmar, e vou para a cena 14, que traduz os resultados em conselho ao praticante.

## c13 · c13-cap · P
### [Tela]
Cartela da cena: "CENA 13 · As perguntas difíceis · Vinte objeções fortes, com resposta. Sem narração: o texto é a cena." Não há números na tela.
### [Fala]
Acabei de listar o que não posso afirmar. Esta cena reúne as vinte objeções mais fortes que eu mesmo fiz ao trabalho, cada uma com a resposta e o limite, do empate até a licença e a latência. Não vou ler as vinte agora. Elas ficam prontas na tela, e abro qualquer uma se a banca quiser. Passo ao que um praticante deve fazer com tudo isso.
### [Cuidado]
- Não leia as vinte objeções no caminho principal. Diga "ficam prontas; abro qualquer uma se a banca quiser" e siga para a cena 14.
- Se a banca levantar uma objeção que está aqui, abra a parada correspondente e responda com a fala dela; a tela e a fala dizem a mesma coisa.

## c13 · c13-q1 · R
### [Tela]
Objeção: "Se os testes não separam o TabFM, por que falar em virada?" Resposta na tela: o líder muda de forma consistente (melhor em 13 de 18; d = 0,68 contra o XGBoost), e o texto o chama de liderança consistente, não confirmada como separação. Com 10 datasets binários e 14 modelos, a diferença crítica cobre quase metade do eixo. Etiqueta [8.3].
### [Fala]
Virada quer dizer que mudou quem lidera, não que um teste separou. O TabFM é o melhor em 13 dos 17 datasets em que roda e tem o melhor posto médio nas três tarefas. Contra o XGBoost, o tamanho de efeito pareado, a diferença média dividida pelo desvio das diferenças, é 0,68. Os testes têm pouco poder: com 14 modelos e 10 datasets binários, a diferença crítica é de 6,27 postos, quase metade do eixo. Por isso digo liderança consistente, nunca superioridade estatística. A objeção seguinte vai no sentido contrário.
### [Se perguntarem]
- **(A92-q1)** E o teste bayesiano, separa o TabFM do XGBoost? **R:** Não. Contra o XGBoost, 0,67 da probabilidade fica em superioridade do TabFM e 0,33 em equivalência prática. Contra o CatBoost, a região mais provável é a equivalência. O Wilcoxon com correção de Holm também não rejeita nenhum par. A liderança se apoia em consistência entre datasets e em tamanho de efeito, não nos testes. *Âncora: cap. 4, seção 4.4; cap. 7, seção 7.1.*
- **(A92-q1)** O TabFM roda em todos os 18? **R:** Não: ele não roda no helena, que tem 100 classes, acima do limite de 10. A dissertação diz "melhor em 13 dos 17 conjuntos em que opera". Na multiclasse, o posto médio dele é uma média sobre os dois datasets em que opera. *Âncora: cap. 1, seção 1.4; cap. 4, seção 4.4.*
- **(A92-q1)** O que é a diferença crítica? **R:** É a distância mínima de posto médio para o pós-teste de Nemenyi declarar dois modelos diferentes. Com 14 modelos e só 10 datasets binários, ela chega a 6,27 postos num eixo de 1 a 14. Quase nenhuma diferença real alcança isso, então o teste não separar não quer dizer que os modelos são iguais. *Âncora: cap. 4, seção 4.4.*
### [Cuidado]
- Não diga "o TabFM é estatisticamente superior". Diga "liderança consistente, não confirmada como separação".

## c13 · c13-q2 · R
### [Tela]
Objeção: "8 de 10 equivalentes é forte demais." Resposta na tela: é o critério leniente, e o texto o chama de afirmação bem mais fraca. Pelo estrito são 3 de 10, os três GBDTs. Etiqueta [8.3].
### [Fala]
Seria, se eu parasse no 8. A ROPE, região de equivalência prática, é a faixa de diferença de AUC que trato como irrelevante: mais ou menos 0,01. O 8 de 10 vem do critério leniente, que só pede a equivalência mais provável que as duas alternativas somadas, e a dissertação o chama de afirmação bem mais fraca. O estrito pede a equivalência como região mais provável em 95% das amostras da posterior. Por ele, são 3 de 10: XGBoost, LightGBM e CatBoost. É essa a afirmação que sustento. Passo ao fluxograma.
### [Se perguntarem]
- **(A92-q2)** E se o raio da ROPE fosse outro? **R:** Fiz a varredura. Com raio de 0,005, 0,01 e 0,02, o leniente dá 2, 8 e 10 equivalentes, e o estrito dá 0, 3 e 5. Por isso a dissertação diz que a conclusão do empate vale para raio a partir de 0,01. Com meio ponto, ela não se sustenta. *Âncora: cap. 4, seção 4.1.*
- **(A92-q2)** A ROPE e os cortes foram fixados antes? **R:** Não. O raio e os cortes foram fixados depois do início da análise, e isso está nas limitações internas. Foi por isso que reportei a varredura de sensibilidade junto. Há também um detalhe da priori: ela põe uma pseudo-observação dentro da ROPE. *Âncora: cap. 4, seção 4.1; cap. 7, seção 7.4.*
- **(A92-q2)** Equivalente a quem? **R:** Ao líder do núcleo de 11 modelos, o TabPFN, em classificação binária. A frase não se estende ao TabFM, nem à multiclasse e à regressão, que são descritivas. *Âncora: cap. 4, seções 4.1 e 4.6.*
### [Cuidado]
- Não diga "oito de dez modelos empatam com o líder" sem o critério. Diga "três de dez pelo critério estrito, os três GBDTs; oito de dez pelo leniente, que é bem mais fraco".

## c13 · c13-q3 · R
### [Tela]
Objeção: "O fluxograma foi avaliado?" Resposta na tela: não. Avaliados foram o roteador (falha sob LODO), as políticas fixas (descritivamente) e o E2 (análise registrada). O fluxograma é declarado como síntese. Etiqueta [8.3].
### [Fala]
Não foi, e o texto diz isso. Avaliei os componentes. O roteador aprendido passou por validação deixando um dataset de fora de cada vez, o LODO, e falhou: acerta menos que a regra trivial da maioria. As políticas fixas foram comparadas por regret, a perda em relação ao melhor modelo de cada dataset, de forma descritiva. O ponto em que a recomendação vira com o peso da latência veio do E2, uma análise registrada. O fluxograma junta esses estudos: é síntese, não política avaliada. A objeção seguinte cobra o regret zero.
### [Se perguntarem]
- **(A92-q3)** Quanto o roteador erra? **R:** Com 11 modelos, ele acerta 0,11 das vezes, contra 0,44 da regra da maioria. Com 14, acerta 0,72 contra 0,78. A regra da maioria sempre aposta na família que mais vence: foundation model, em 8 de 18 e em 14 de 18. Ele perde para essa regra nos dois estudos. *Âncora: cap. 5, seção 5.2; cap. 7, seção 7.1.*
- **(A92-q3)** Se nada no fluxograma foi testado, de onde vêm as perguntas dele? **R:** São quatro perguntas, feitas em ordem antes de treinar: orçamento de latência, limite arquitetural de mais de dez classes, exigência de explicações auditáveis e, sem restrição ativa, foundation model primeiro, comparado com um GBDT ajustado. A primeira e a última se apoiam nos estudos, o E2 e as políticas fixas. As duas do meio são restrições de admissibilidade que nenhum estudo mede. *Âncora: cap. 5, seção 5.5.*
- **(A92-q3)** Mas a contribuição 3 diz "avaliado, não apenas descrito". **R:** Diz, e na mesma frase define o que foi avaliado: o componente aprendido, que falha sob LODO, as políticas fixas, comparadas de forma descritiva, e o ponto de inversão do E2. E termina dizendo que o fluxograma é a síntese desses estudos, não uma política avaliada. *Âncora: cap. 1, seção 1.4.*
### [Cuidado]
- Não diga "fluxograma avaliado" nem "arcabouço validado". Diga "os componentes foram avaliados; o fluxograma é síntese".
- Não diga "o roteador recomenda". Diga "o roteador aprendido falha sob LODO".

## c13 · c13-q4 · R
### [Tela]
Objeção: "'FM primeiro' com regret zero é oráculo." Resposta na tela: é o teto da família. A política executável, sempre TabFM, mantém a mediana zero, com média 0,080 e pior caso 1,000; por isso a recomendação inclui comparar com um GBDT ajustado. Etiqueta [8.3].
### [Fala]
É, e a tabela diz isso. O regret normalizado vai de zero, quando a escolha contém o melhor modelo do dataset, a um, quando ela é a pior. O zero de "foundation model primeiro" credita à família o melhor dos dois foundation models em cada dataset, coisa que ninguém sabe de antemão: é o teto da família. A política executável é "sempre TabFM": mediana zero, média 0,080 e pior caso 1,000, o último lugar no telco. Por isso a recomendação manda comparar com um GBDT ajustado antes de adotar. Passo ao tamanho do ganho.
### [Se perguntarem]
- **(A92-q4)** O 0,080 é bom ou ruim? **R:** Pela média, é pior que o 0,051 da árvore do roteador, e eu registro isso contra mim, embora essa árvore falhe como preditor. A mediana zero diz que, na maioria dos datasets, o TabFM sozinho já é o melhor. A média é puxada por poucos casos ruins, e o pior deles é o telco. *Âncora: cap. 7, seção 7.1; cap. 5, seção 5.3.*
- **(A92-q4)** Por que o pior caso é 1,000? **R:** Porque no telco o TabFM fica em último. Esse último lugar carrega uma ressalva de pré-processamento: a coluna TotalCharges virou categórica, e com ela numérica o TabFM vai a melhor do dataset. É a objeção 15 desta cena. *Âncora: cap. 3, seção 3.9; cap. 7, seção 7.3 (Tabela 7.1).*
- **(A92-q4)** Há uma política executável do lado dos GBDTs na tabela? **R:** Não. As linhas de família da tabela são todas tetos, para as três famílias. Sobre quantos datasets? Sobre os 17 em que os foundation models operam, numa avaliação descritiva. *Âncora: cap. 5, seção 5.3; cap. 7, seção 7.3.*
### [Cuidado]
- Não diga "foundation model primeiro tem regret zero" sem dizer "teto da família". Diga "teto de 0; a política executável, sempre TabFM, tem mediana 0 e média 0,080".

## c13 · c13-q5 · R
### [Tela]
Objeção: "Um ganho de 1,4% de CRPS importa?" Resposta na tela: é pequeno na mediana, e o trabalho diz isso. O ganho está concentrado nas caudas (∼8% de redução de custo em decisões assimétricas), a ∼10² µs/linha. O negativo (a média não se transfere) e a regra de quando destilar valem independentemente do tamanho. Etiqueta [8.3].
### [Fala]
É pequeno na mediana, e o trabalho diz modesto. O CRPS é a nota de uma distribuição prevista inteira; menor é melhor. O ganho mediano do aluno sobre o controle é de 1,4 a 2,8%, e cito primeiro o 1,4, com os dois braços re-sintonizados. O ganho não é uniforme: numa decisão em que faltar custa nove vezes mais que sobrar, o custo cai cerca de 1% no centro e cerca de 8% nas caudas. E dois resultados não dependem do tamanho: o negativo da média e a regra de quando destilar. Sigo para o QRF.
### [Se perguntarem]
- **(A92-q5)** O 8% nas caudas é uma segunda evidência? **R:** Não é independente. Ele vem do perfil exploratório, declarado antes, do experimento E3. O custo dessa decisão no nível 0,90 é, por construção, a perda pinball nesse nível, e o CRPS é a média das pinballs. É o mesmo ganho dito na unidade do problema. *Âncora: cap. 6, seção 6.8.*
- **(A92-q5)** Por que citar o 1,4 primeiro? **R:** Porque os hiperparâmetros herdados do benchmark exageravam a magnitude. Re-sintonizados os dois braços, o placar ficou em 16 de 20, mas a retenção mediana caiu de 0,19 para 0,12, e o ganho, de 2,8 para 1,4%. A média da retenção re-sintonizada é de menos 0,02, puxada pelas derrotas. Por isso concluo pelo sinal e pela mediana. *Âncora: cap. 6, seção 6.4.*
- **(A92-q5)** A quanto serve o aluno? **R:** De 99 a 169 microssegundos por linha, nos casos medidos da fronteira. É a ordem de cem microssegundos, não de um microssegundo como um GBDT comum. *Âncora: cap. 6, seção 6.5; cap. 7, seção 7.1.*
### [Cuidado]
- Não diga "aluno de microssegundos". Diga "cerca de cem microssegundos por linha" (medido: 99 a 169).
- Não diga "o aluno melhora 2,8%". Diga "ganho mediano de 1,4 a 2,8%, com o 1,4 como estimativa conservadora".

## c13 · c13-q6 · R
### [Tela]
Objeção: "O QRF não faz o mesmo, sem professor?" Resposta na tela: em 3 de 20 datasets, sim; por isso a regra manda testá-lo antes. Contra o melhor de QRF e NGBoost padrão, o aluno vence em 17 de 20; contra um oráculo de quatro alternativas, em 12 de 20. Etiqueta [8.3].
### [Fala]
Em 3 dos 20 datasets, faz melhor que o aluno. O QRF, floresta de regressão quantílica, guarda os alvos de treino em cada folha e lê os quantis dali, sem professor. Por isso a regra manda testar um QRF padrão antes de destilar: custa segundos. Contra o melhor entre QRF e NGBoost padrão, o aluno vence em 17 de 20. Contra a melhor de quatro alternativas sem professor, escolhida por um oráculo em cada dataset, vence em 12 de 20, e o teste não rejeita. Reporto as duas contas. Passo à leitura intermediária.
### [Se perguntarem]
- **(A92-q6)** Quais são os três datasets em que o QRF vence? **R:** No wine_quality, o QRF padrão vence até o professor. No california de alvo binarizado, ele tem CRPS de 0,084 na mesma faixa de latência do aluno. No physiochemical_protein, o professor tem vantagem grande, mas o aluno retém pouco, e o QRF, com 1,528, fica entre o aluno, 1,736, e o professor, 1,212. *Âncora: cap. 6, seção 6.7.*
- **(A92-q6)** Quais são as quatro alternativas do oráculo, e quais os p-valores? **R:** O controle, uma gaussiana em torno da predição pontual, o QRF e o NGBoost. Contra o melhor dos dois padrão, o teste de sinal unilateral dá p de 0,0013. Contra o oráculo, p de 0,25. O oráculo escolhe olhando o resultado, então é favorável demais à alternativa. *Âncora: cap. 6, seção 6.7.*
- **(A92-q6)** O QRF é mais rápido que o aluno? **R:** É. Serve de 4,1 a 21,4 microssegundos por linha, e o NGBoost, de 12,2 a 31,9. Os dois operam no regime de latência do aluno, e é por isso que testá-los primeiro é passo obrigatório da regra. Os dois estão em configuração padrão: um padrão forte, não ajustado ao limite. *Âncora: cap. 6, seção 6.7.*
### [Cuidado]
- Não diga "o aluno vence as alternativas clássicas". Diga "vence o melhor de QRF e NGBoost padrão em 17 de 20; contra o oráculo de quatro, 12 de 20, sem rejeitar".

## c13 · c13-q7 · R
### [Tela]
Objeção: "Vocês olharam os dados no meio do experimento." Resposta na tela: sim, está declarado, e foi corrigido como desenho sequencial de dois estágios: p de 0,006 para 0,0189. Etiqueta [8.3].
### [Fala]
Sim, e está declarado. As hipóteses H1 a H3 foram registradas antes de qualquer execução. O teste de sinal e a regra de elegibilidade da extensão foram fixados numa leitura intermediária, com 15 datasets, 11 retenções positivas e p de 0,059. Depois completei para 20. Olhar no meio dá duas chances de acertar por acaso. Tratei o procedimento como desenho sequencial de dois estágios, e o p final passa de 0,006 para 0,0189. É esse que cito. Os cinco datasets acrescentados deram cinco positivos. Passo à origem do ganho.
### [Se perguntarem]
- **(A92-q7)** Como a correção sequencial dá 0,0189? **R:** O procedimento de dois estágios tem erro tipo I global de 0,0283, abaixo de 5%, porque os níveis atingíveis do teste de sinal exato nos dois estágios são 0,0176 e 0,0207. Ordenando os resultados pelos estágios, na ordem em que as leituras aconteceram, o p final é 0,0189. *Âncora: cap. 6, seção 6.2.*
- **(A92-q7)** Por que não Bonferroni? **R:** Bonferroni daria 0,0118, um número menor e mais favorável. Escolhi a ordenação por estágios porque ela respeita a ordem real das leituras. A extensão sozinha, cinco positivos em cinco, dá p de 0,03125, que é um sobre 32. *Âncora: cap. 6, seção 6.2.*
- **(A92-q7)** Então o 16 de 20 é pré-registrado? **R:** As hipóteses são. O teste de sinal que julga o 16 de 20 não: ele foi fixado na leitura intermediária. Por isso, no quadro de hipóteses, ele entra como instrumento, sem selo. *Âncora: cap. 6, seção 6.2.*
### [Cuidado]
- Não diga "hipótese pré-registrada com p de 0,019". Diga "teste fixado na leitura intermediária, com a correção sequencial: p de cerca de 0,019".

## c13 · c13-q8 · R
### [Tela]
Objeção: "O ganho vem do prior do professor ou de regredir em alvos suavizados?" Resposta na tela: não foi separado: nenhum braço destila de um professor sem pré-treino. Está nas limitações. Etiqueta [8.3].
### [Fala]
Não foi separado, e está nas limitações. Entre o aluno e o controle mudam juntos o alvo, que passa a ser a curva do professor, e, com ele, a perda. E nenhum braço destila de um professor sem pré-treino. Então meço o efeito do par professor e receita, não o do prior isolado. Tenho um indício indireto, e é leitura minha: o aluno pontual também aprende um alvo suave e vence o controle em só 4 de 20. Mas indício não é controle. O braço que falta é um professor sem pré-treino. Passo ao pré-treino.
### [Se perguntarem]
- **(A92-q8)** Que braço resolveria? **R:** Um professor do mesmo tipo, mas sem pré-treino, destilado com a mesma receita. Se o ganho persistisse, viria da suavização dos alvos; se sumisse, do prior. Esse braço não foi rodado. *Âncora: cap. 6, seção 6.10; cap. 7, seção 7.4.*
- **(A92-q8)** A re-sintonia não ajuda a separar? **R:** Ajuda pouco, e digo que é leitura minha. Re-sintonizar os dois braços mantém o 16 de 20, o que afasta a ideia de que o ganho era só uma diferença de hiperparâmetros. Mas não separa o prior do alvo suave. *Âncora: cap. 6, seção 6.4; a leitura é inferência, não frase da dissertação.*
### [Cuidado]
- Não diga "o aluno aprende o que o TabPFN sabe". Diga "o aluno herda parte da vantagem do par professor e receita; o prior não foi isolado".

## c13 · c13-q9 · R
### [Tela]
Objeção: "O TabPFN não viu o higgs no pré-treino?" Resposta na tela: o checkpoint de classificação foi afinado em 43 datasets reais que incluem o higgs. Medido com o checkpoint só sintético nos 12 de classificação: diferenças de AUC entre −0,0051 e +0,0002; no higgs, o sintético é até melhor (0,8113 contra 0,8111). O regressor é sintético puro. Etiqueta [8.2].
### [Fala]
O checkpoint padrão de classificação viu, sim. Checkpoint é um conjunto de pesos salvo, e esse foi afinado em 43 datasets reais, entre eles o higgs. O meu hold-out protege contra vazamento no meu trabalho, não no pré-treino. Então medi: repeti o ajuste final com o checkpoint só sintético, nos doze datasets de classificação em que o TabPFN roda. A AUC muda entre menos 0,0051 e mais 0,0002. No higgs, o sintético é até um pouco melhor. E o checkpoint de regressão, o professor da destilação, é sintético puro. Passo à validação aninhada.
### [Se perguntarem]
- **(A88)** Então não há risco de contaminação? **R:** Há um risco que não se elimina. Ele tem duas camadas. A primeira eu medi, e é esta. A segunda é difusa: quem constrói os modelos conhece os benchmarks públicos e pode ajustar o prior e a política de inferência a eles, versão após versão, sem ter visto nenhum dataset específico. Por isso concluo no nível de regime, não por célula, e mantenho o eixo de custo, que não depende disso. *Âncora: cap. 3, seção 3.9; cap. 7, seção 7.4.*
- **(A92-q9)** Só o higgs está no pré-treino? **R:** O higgs está, segundo a lista que a dissertação usa. O cardiovascular_disease provavelmente está, mas isso foi checado por nome, não linha a linha. A medição foi feita com uma semente, e a mediana da diferença é de menos 0,0002. *Âncora: cap. 3, seção 3.9.*
- **(A88)** E o TabFM? **R:** O TabFM declara pré-treino só sintético, num relatório técnico sem revisão por pares. Eu não tenho como medir isso: avalio o que os autores declaram. *Âncora: cap. 3, seção 3.9.*
### [Cuidado]
- Não diga "não há contaminação". Diga "o afinamento em dados reais não explica a posição do TabPFN nestes doze datasets, com uma semente; o risco difuso permanece".

## c13 · c13-q10 · R
### [Tela]
Objeção: "Sem validação cruzada aninhada, os números não são otimistas?" Resposta na tela: os dos folds externos são, e por isso nenhum resultado reportado sai deles; servem só a papéis internos, como estabilidade. Todo número reportado vem do hold-out prévio, que nenhum estágio de seleção observou. Etiqueta nova: [cap. 3, seção 3.4].
### [Fala]
Na validação cruzada aninhada, a busca de hiperparâmetros é refeita dentro de cada dobra de teste. Não fiz isso. A busca roda uma vez por par, nos 80% de desenvolvimento, e as dobras externas reusam esses dados. Por isso os números delas são otimistas, e nenhum resultado reportado sai delas. Todo número reportado vem do hold-out de 20%, separado antes de tudo, que nenhuma etapa de seleção viu. O que perco é a variância da partição: há uma só por dataset. Passo aos orçamentos de busca.
### [Se perguntarem]
- **(A92-q10)** Quanto pesa ter uma partição só? **R:** Depende do tamanho do hold-out. O intervalo de confiança por bootstrap tem meia largura de cerca de 0,005 de AUC no adult, com 9.769 linhas no hold-out, e de 0,073 no credit_g, com 200. Por isso nenhuma conclusão se apoia num dataset só, e a inferência agrega postos entre datasets. *Âncora: cap. 3, seção 3.9.*
- **(A92-q10)** A destilação também é não aninhada? **R:** É. Ela herda o desenho do benchmark, e isso está nas limitações da destilação. *Âncora: cap. 6, seção 6.10.*
### [Cuidado]
- Não diga "os números das dobras são confiáveis". Diga "os das dobras são otimistas e não são reportados; todo número reportado vem do hold-out".

## c13 · c13-q11 · R
### [Tela]
Objeção: "Os orçamentos de busca são desiguais." Resposta na tela: por desenho, 100 trials para GBDT e 25 para deep learning, cujo trial custou de 26 a 57× mais, conforme a mediana. O viés residual favorece o deep learning em tempo de busca, que ainda assim não vence. Exceção declarada: no adult, os DL legados tiveram 100 trials. Etiqueta nova: [cap. 3, seção 3.4].
### [Fala]
São, por desenho. Um trial, ou tentativa, é uma configuração de hiperparâmetros treinada e avaliada. As árvores tiveram 100 tentativas e as redes, 25. A premissa era que uma tentativa de rede custaria umas quatro vezes mais. Medi, e custou de 26 a 57 vezes mais, conforme a mediana tomada. Em tempo de busca, o viés favorece as redes, e mesmo assim elas não vencem. Em número de configurações, admito, as árvores tiveram quatro vezes mais. É assimetria por desenho, medida e declarada. Passo ao TabFM.
### [Se perguntarem]
- **(A92-q11)** Qual é a exceção do adult? **R:** No adult, as sete redes mais antigas tiveram 100 tentativas, e ainda assim não superam os GBDTs. Por isso o adult fica fora dos agregados de custo de busca. Os foundation models não são ajustados. *Âncora: cap. 3, seção 3.4.*
- **(A92-q11)** Houve um controle com o mesmo número de tentativas para todos? **R:** Não houve. O que tenho é a disparidade medida: o tempo total de busca das redes ficou de 1,1 a 140 vezes acima, conforme o par de modelos. A frase sobre as árvores terem mais configurações é conta direta de 100 contra 25, não um resultado à parte. *Âncora: cap. 3, seção 3.4.*
### [Cuidado]
- Não diga "o viés favorece as redes" sem dizer em quê. Diga "em tempo de busca favorece as redes; em número de configurações, as árvores".

## c13 · c13-q12 · R
### [Tela]
Objeção: "O TabFM nem tem artigo revisado." Resposta na tela: correto. Tudo vale para a v1.0.1 (julho de 2026, commit fixado); o relatório técnico saiu no fim de setembro e não passou por revisão por pares. As conclusões são sobre essa versão; a sensibilidade de versão é trabalho futuro. Etiqueta [8.2].
### [Fala]
Correto. Tudo o que digo sobre o TabFM vale para a versão 1.0.1, com o commit fixado, isto é, o código congelado num ponto exato do histórico. Os pesos saíram em junho de 2026, e o relatório técnico apareceu no fim de setembro, sem revisão por pares. Por isso trato o TabFM como replicação, por outro laboratório, do paradigma do TabPFN, e não afirmo nada sobre versões futuras. Aplico o mesmo critério aos meus dois relatórios técnicos, também não revisados. Passo aos modelos mais novos.
### [Se perguntarem]
- **(A92-q12)** A tela diz julho de 2026. A dissertação diz isso? **R:** A dissertação que a banca leu diz que os pesos saíram em junho de 2026 e que a versão está fixada na 1.0.1. O mês da 1.0.1, julho, está no relatório estendido. *Âncora: cap. 2, seção 2.7; cap. 3, seção 3.9; relatório estendido (conclusão).*
- **(G-I5)** Os seus dois relatórios técnicos foram publicados ou revisados? **R:** Não. São dois relatórios em inglês, públicos no repositório, sem revisão por pares, e a dissertação diz isso com essas palavras. Um condensa o benchmark e o arcabouço; o outro, a destilação. A dissertação é o texto de referência e diz o que é novo em relação a eles: o E2, os resultados por dataset do E1 e a análise por instância. *Âncora: cap. 1, seção 1.5.*
- **(A92-q12)** Por que incluir um modelo sem artigo revisado? **R:** Porque ele saiu com pesos abertos durante o estudo, e medi-lo semanas depois do lançamento, sob o mesmo protocolo dos outros, é parte do que o benchmark oferece. O preço é que toda conclusão sobre ele fica presa à versão fixada. *Âncora: cap. 2, seção 2.7; cap. 7, seção 7.4.*
### [Cuidado]
- Não diga "o TabFM foi publicado em julho". Diga "pesos em junho de 2026; a versão fixada, a 1.0.1, é de julho, segundo o relatório estendido; relatório técnico no fim de setembro, sem revisão por pares".

## c13 · c13-q13 · R
### [Tela]
Objeção: "Por que não TabICLv2, TabPFN-3 ou 3.5?" Resposta na tela: o TabICLv2 e o TabPFN-3, anteriores ao fechamento do elenco, não foram considerados: limitação do elenco, declarada. O professor foi fixado no TabPFN-2.5 por comparabilidade com o benchmark (relatório estendido); repetir o protocolo com o TabPFN-3 e o 3.5 é o primeiro trabalho futuro. Etiqueta [8.2].
### [Fala]
São dois casos. O TabICLv2 e o TabPFN-3 já existiam quando fechei o elenco de modelos, em 13 de julho de 2026, e não foram considerados. É limitação do elenco, não efeito de data. O TabPFN-3.5 é posterior e ficou fora por data. Na destilação, mantive como professor o TabPFN-2.5, a versão fixada no benchmark; o motivo está no relatório estendido. Não sei se um professor mais forte aumenta a retenção. Repetir o protocolo com o TabPFN-3 e o 3.5 é o primeiro trabalho futuro. Passo às KANs.
### [Se perguntarem]
- **(A91)** Por que o professor é o 2.5? **R:** O relatório estendido dá dois motivos: é a mesma versão fixada no benchmark, o que mantém a comparação, e a operação dela estava verificada na GPU de 16 GB. A dissertação que a banca leu não traz essa frase; ela diz só que o professor foi um, o TabPFN-2.5, e põe isso como limitação. *Âncora: cap. 6, seção 6.10; cap. 7, seção 7.4; relatório estendido (escolha do professor).*
- **(A91)** E se um professor mais novo mudasse o resultado? **R:** Pode mudar, e eu não sei para que lado. Jeong e colegas relatam ganhos pontuais com o TabPFN v3 e o TabICLv2, sob outra receita. A pergunta em aberto é se a retenção cresce com a força do professor e se o negativo pontual resiste. É o primeiro item do trabalho futuro. *Âncora: cap. 7, seção 7.5; cap. 2, seção 2.7.*
- **(A92-q13)** O TabPFN-3 não saiu depois do fechamento do elenco? **R:** Não. A primeira versão dele no arXiv é de 13 de maio de 2026, e o elenco fechou em 13 de julho. Por isso a dissertação diz "anterior ao fechamento do elenco, não considerado", e chama isso de limitação do elenco, não de efeito de data. A data de fechamento está no relatório estendido. *Âncora: cap. 2, seção 2.7; cap. 3, seção 3.9; cap. 7, seção 7.4; relatório estendido (fechamento do elenco).*
### [Cuidado]
- Não diga "o TabPFN-3 saiu depois". Ele saiu em maio de 2026 (arXiv, 13/05), antes do fechamento do elenco, em 13/07. Diga "anterior ao fechamento do elenco; não foi considerado; é limitação do elenco".
- Não dê motivo para a ausência do TabPFN-3 no benchmark (custo, licença, tempo) que a dissertação não dá.

## c13 · c13-q14 · R
### [Tela]
Objeção: "O KAN não perdeu por implementação ruim?" Resposta na tela: pode ter pesado, e está declarado: o TabKAN é reimplementação própria, o KAN teve normalização e grid adaptadas, e os dois treinam com AdamW em mini-lotes em vez do L-BFGS. A conclusão vale para este protocolo; um estudo com ajuste dedicado separaria método de receita. Etiqueta nova: [cap. 4, seção 4.4].
### [Fala]
Pode ter pesado, e está declarado. Numa KAN, rede de Kolmogorov-Arnold, cada ligação aplica uma curva aprendida ao número que passa, e o neurônio só soma. O TabKAN é reimplementação minha, e o KAN usa uma base pública com normalização e grade adaptadas, sem refinamento da grade. Os dois treinam com AdamW em mini-lotes, em vez do L-BFGS em lote completo, para ficar uniformes com as outras redes. Resultado fraco de modelo reimplementado confunde método e implementação. Como checagem, o TabKAN chega a 0,914 de AUC no adult. A conclusão vale para este protocolo. Passo ao telco.
### [Se perguntarem]
- **(A92-q14)** O 0,914 se compara a quê? **R:** Ao 0,905 que os autores do TabKAN reportam no adult para a mesma variante, a ChebyKAN, na Tabela 2 do artigo. É uma checagem de que a reimplementação não está quebrada, não uma prova de que é ótima. *Âncora: cap. 3, seção 3.3.*
- **(A92-q14)** Onde as KANs ficaram? **R:** No último terço nas três tarefas, embora sejam baratas de servir. Esse é o resultado negativo independente da contribuição 2, e ele vale para estas reimplementações, sob este protocolo. *Âncora: cap. 4, seção 4.4; cap. 1, seção 1.4.*
- **(A92-q14)** O artigo do TabKAN não mostra o contrário? **R:** A dissertação nota que o XGBoost de referência deles parece subajustado: 0,726 de AUC em credit_g, contra 0,767 aqui. Isso ajudaria a explicar a diferença, mas é uma leitura, não uma medição minha do protocolo deles. *Âncora: cap. 2, seção 2.7.*
### [Cuidado]
- Não diga "as KANs não funcionam em tabelas". Diga "nas minhas reimplementações, sob este protocolo, ficaram no último terço".
- "KANs com ajuste dedicado" como trabalho futuro está no relatório estendido, não na lista da dissertação curta.

## c13 · c13-q15 · R
### [Tela]
Objeção: "O último lugar do TabFM no telco não é do pré-processamento?" Resposta na tela: em parte, e o texto mostra: TotalCharges vira categórica com 6.531 níveis. Com a coluna numérica, a AUC do TabFM vai de 0,8233 a 0,8515, de último a melhor. É idiossincrasia que penaliza só o TabFM, declarada nas limitações. Etiqueta nova: [cap. 3, seção 3.9].
### [Fala]
Em boa parte é, e eu mostro. A coluna TotalCharges chega do OpenML como texto e vira uma categórica com 6.531 níveis, então quase todo o hold-out recebe o código de categoria desconhecida. O tratamento é igual para os 14 modelos. Reavaliando todos com a coluna numérica, os outros mudam entre menos 0,003 e mais 0,006 de AUC, e só o TabFM sobe: de 0,8233, o último, para 0,8515, o melhor. Mantive o resultado do protocolo e declarei a idiossincrasia. Passo à produção.
### [Se perguntarem]
- **(A92-q15)** Onde essa idiossincrasia pesa? **R:** Em dois lugares. No pior caso da política "sempre TabFM", que é justamente o telco. E na análise por instância do telco, que não foi refeita com a coluna numérica. Com ela numérica, o segundo lugar seria o LightGBM, com 0,8505. *Âncora: cap. 3, seção 3.9; cap. 4, seção 4.5.*
- **(A92-q15)** Por que só o TabFM sofre? **R:** A dissertação mostra que só ele muda, mas não diagnostica o porquê. Não investiguei a causa, e qualquer explicação seria especulação. *Âncora: cap. 3, seção 3.9.*
### [Cuidado]
- Não diga "o TabFM é ruim no telco". Diga "último lugar sob uma idiossincrasia de pré-processamento declarada; com a coluna numérica, é o melhor do dataset".

## c13 · c13-q16 · R
### [Tela]
Objeção: "Esse aluno destilado pode ir para produção?" Resposta na tela: não sem licença. Os pesos do TabPFN-2.5 e do TabFM são não comerciais, e a licença do TabPFN veda treinar com as suas saídas um modelo "competitivo" com ele (cláusula: cap. 7, seção 7.4). Os resultados valem para pesquisa e avaliação. Etiqueta [8.2].
### [Fala]
Não sem licença. Os pesos do TabPFN-2.5 e do TabFM têm licença não comercial, e a dissertação registra uma cláusula a mais na do TabPFN: ela proíbe usar as saídas para treinar ou destilar um modelo competitivo com ele. O aluno é resultado de pesquisa; levá-lo à produção exige rever esses termos. Há também um cuidado técnico: o aluno cumpre a cobertura registrada em só 10 de 20 datasets, o passo que a corrige foi pilotado em cinco, e a regra de quando destilar não foi testada fora da amostra. Passo à novidade.
### [Se perguntarem]
- **(A90)** A destilação da dissertação viola a licença? **R:** A licença permite teste, avaliação e pesquisa sem ganho comercial, e este trabalho é isso. A cláusula do modelo competitivo é uma restrição adicional, e a qualificação de competitivo cabe ao licenciante, não a mim. O que posso dizer é o que medi: na mediana, o aluno retém de 12 a 19% da vantagem do professor. A dissertação não discute a interpretação jurídica, e isto não é parecer jurídico. *Âncora: cap. 7, seção 7.4 (licenças e cláusula do competitivo); relatório estendido, apêndice (texto das cláusulas, conferido na fonte em 23/11/2026).*
- **(A90)** Num dataset o aluno iguala o professor. Isso não é competitivo? **R:** No pumadyn32nh, sim, o aluno chega ao CRPS do professor: 0,0124 contra 0,0124, retenção de 1,057. Mas na mediana dos 20 ele retém de 12 a 19%, e em quatro fica atrás do próprio controle. Eu não decido se isso é competitivo no sentido da licença. Afirmo o regime em que trabalhei: pesquisa, sem uso comercial. *Âncora: cap. 6, seção 6.4; relatório estendido, apêndice.*
- **(A92-q16)** Tirando a licença, o aluno estaria pronto? **R:** Não. A cobertura registrada vale em só 10 de 20 datasets, e o passo que a corrige foi pilotado em 5. A regra de quando destilar foi derivada nos mesmos 20 datasets, sem teste fora da amostra. E a latência foi medida em lote, numa única máquina. *Âncora: cap. 6, seções 6.4, 6.6 e 6.9; cap. 7, seção 7.4.*
### [Cuidado]
- Não diga "a licença permite destilar para pesquisa". Diga "a licença permite uso não comercial de pesquisa; a cláusula do modelo competitivo é uma restrição adicional, e a qualificação cabe ao licenciante".
- Se citar a cláusula, diga a origem: "a dissertação a registra nas limitações; o texto integral está no relatório estendido".

## c13 · c13-q17 · R
### [Tela]
Objeção: "O que é novo, se o Pocket FM já destila foundation models?" Resposta na tela: destilar FM tabular em aluno rápido é do Pocket FM, em classificação, e o texto não reivindica a primeira destilação. O aberto, até a busca de novembro de 2026, era regressão distribucional, a fronteira de três estratégias e o TabFM como professor distribucional. Etiqueta nova: [cap. 2, seção 2.7].
### [Fala]
Destilar um foundation model tabular num aluno rápido é do Pocket FM, de maio de 2026, em classificação, e não reivindico a primeira destilação. Deles adotei a rotulagem fora da dobra. O aberto, até a minha última busca, em novembro de 2026, era outra medição: transferir as curvas de quantis em regressão e avaliar por CRPS e cobertura contra um controle; comparar destilar, comprimir o contexto e encolher o ensemble; e testar o TabFM como professor distribucional, com resposta negativa. Não há mecanismo novo. Passo a Jeong e colegas.
### [Se perguntarem]
- **(A84)** O que quer dizer "até a busca de novembro"? **R:** Que conferi a literatura em datas registradas, de julho a 23 de novembro de 2026, e não afirmo nada além delas. A dissertação descreve a lacuna como composição de peças que já existiam, medida sob protocolo uniforme, e diz que não reivindica a primeira destilação de foundation models tabulares. *Âncora: cap. 2, seções 2.7 e 2.8; relatório estendido (datas das buscas).*
- **(N65)** E se saiu algo depois de 23 de novembro? **R:** Então a frase tem de ser lida com a data. O memorando de novidade registra até o que derrubaria a alegação: a Prior Labs estender o seu motor de destilação, que é comercial e fechado, à regressão distribucional. Se algo assim saiu depois, cai o adjetivo, não a medição. *Âncora: relatório estendido (apêndice, cronologia das buscas); `docs/memo-novidade-destilacao.md`.*
- **(A84)** Já não se destilava incerteza antes? **R:** Sim, fora dos foundation models, desde 2015, com professores de pesos ou membros acessíveis e alunos que são redes. Em dados tabulares, a incerteza de um ensemble profundo já foi destilada e avaliada por CRPS e cobertura. O que faltava era a composição: foundation model tabular como professor, aluno de árvores e controle treinado por pinball. *Âncora: cap. 2, seção 2.7.*
- **(A92-q17)** O TabFM como professor já não existia? **R:** Como professor pontual, sim: um repositório público destila o TabFM em XGBoost, em classificação e regressão pontual. O que testei foi o TabFM como professor de distribuições, e a resposta foi negativa. Na regressão ele devolve um número só, e a dispersão do seu ensemble, checada num único dataset de alvo binarizado, deu CRPS de 0,524 contra 0,069 do professor e cobertura de 16,3% no nominal de 80%. *Âncora: cap. 2, seção 2.7; cap. 6, seção 6.10.*
### [Cuidado]
- Não diga "primeira destilação de foundation model tabular". Diga "não reivindico a primeira destilação; o aberto era a regressão distribucional".
- Não diga "ninguém fez isso". Diga "nenhum trabalho encontrado nas buscas datadas, a última em 23 de novembro de 2026".

## c13 · c13-q18 · R
### [Tela]
Objeção: "Jeong et al. ganham no ponto. Por que vocês não?" Resposta na tela: receita diferente: rotulagem com contexto completo, consultas sintéticas, aluno só com predições do professor, TabPFN v3 e TabICLv2. A varredura de pool mostra ganho residual só com poucos dados. Leituras compatíveis; reconciliação proposta, não demonstrada. Etiqueta [7.9].
### [Fala]
A receita deles difere em eixos que não repliquei: rotulam com o contexto completo, ampliam os dados com consultas sintéticas, treinam o aluno só com as predições do professor e usam o TabPFN v3 e o TabICLv2. No meu protocolo, o aluno pontual vence o controle em só 4 de 20. Variando o tamanho do pool, os dados de treino do aluno, o ganho aparece só em wine_quality com 800 linhas e some a partir de 2.000. Minha hipótese: o ganho pontual é de poucos dados. É proposta, não demonstração. Passo à cobertura.
### [Se perguntarem]
- **(A92-q18)** De que tamanho é o ganho com poucos dados? **R:** Em wine_quality, com pool de 800 linhas, a diferença é de mais 0,026. No california de alvo binarizado sobra mais 0,005 com 2.000. Os tamanhos varridos foram 800, 2.000 e 8.000. *Âncora: cap. 6, seção 6.3.*
- **(A80)** Então vocês discordam de Jeong et al.? **R:** Não afirmo isso. As duas leituras são compatíveis se o ganho pontual depender de poucos dados ou da receita deles. Eu não testei a receita deles, então a reconciliação fica como hipótese de moderação. *Âncora: cap. 6, seção 6.3; cap. 2, seção 2.7.*
- **(N66)** O artigo deles saiu antes ou depois dos seus experimentos? **R:** Saiu em 1º de outubro de 2026. O núcleo da destilação, H1 a H3 nos 20 datasets, estava fechado desde 20 de julho. Os experimentos complementares, como o E1, o E3, as ablações e a re-sintonia, vieram depois. O trabalho deles é contemporâneo e posterior ao núcleo, não a todos os experimentos. *Âncora: cap. 2, seção 2.7; histórico do repositório.*
### [Cuidado]
- Não diga "reconciliamos com Jeong et al.". Diga "a reconciliação é proposta, não demonstrada".

## c13 · c13-q19 · R
### [Tela]
Objeção: "Se a cobertura falha em 10 de 20, o aluno é calibrado?" Resposta na tela: não por construção, e H2 não se confirma como conjunção. O ganho de calibração é comparativo (o OOF aproxima a cobertura em 0,5 a 5,1 p.p.); um passo conformal a aproximou do nominal num piloto de 5 datasets, e a combinação não foi medida nos 20. Etiqueta [8.2].
### [Fala]
Não por construção. Cobertura é a fração dos valores observados dentro do intervalo previsto, aqui o de 80%. O critério registrado era ficar a até cinco pontos do nominal: o aluno cumpre em 10 de 20 datasets. Por isso a H2, que juntava CRPS e cobertura, não se confirma como conjunção. O ganho é comparativo: rotular fora da dobra deixa a cobertura de 0,5 a 5,1 pontos mais perto do nominal. Um passo de calibração no estilo conformal a aproximou mais, num piloto de 5 datasets; nos 20, não medi. Resta a latência.
### [Se perguntarem]
- **(A92-q19)** De onde vem o 0,5 a 5,1? **R:** De uma ablação em quatro datasets, no cap. 6, seção 6.6, que rotula o pool dentro da amostra em vez de fora da dobra. No desempenho preditivo, o CRPS quase não muda; o que o vazamento estraga é a calibração. A rotulagem fora da dobra protege a calibração, e não o desempenho preditivo. *Âncora: cap. 6, seção 6.6.*
- **(A98)** Se o passo conformal conserta a cobertura, para que o professor? **R:** No piloto, o passo aproximou a cobertura do nominal em 5 de 5 no aluno e em 3 de 5 no controle, com o CRPS essencialmente inalterado. Corrigida a cobertura dos dois, a vantagem de CRPS do aluno continua. A dissertação lê destilar e conformalizar como complementares. Não comparei com aplicar o passo sobre o professor nem sobre um QRF. *Âncora: cap. 6, seção 6.6; cap. 7, seção 7.5.*
- **(N56)** Então por que a H2 não é dada como confirmada? **R:** Porque a H2 registrada pedia a cobertura do aluno puro, sem reparo, e isso vale em 10 de 20. O passo veio depois, como piloto em 5 datasets. Um piloto não muda o veredito de uma hipótese registrada. *Âncora: cap. 6, seções 6.2 e 6.6.*
### [Cuidado]
- Não diga "o aluno é calibrado" nem "o conformal garante a cobertura". Diga "um passo de calibração no estilo conformal aproximou a cobertura do nominal, em piloto de 5 datasets". Não atribua ao piloto a garantia formal do método padrão: o código aplica uma correção por nível de quantil, sem o termo n+1.
- A tela diz "passo conformal"; na fala, o campo se chama "predição conformal".

## c13 · c13-q20 · R
### [Tela]
Objeção: "A latência medida no adult vale em outros dados e máquinas?" Resposta na tela: em outros dados, verificado: rankings estáveis entre datasets (Spearman 0,78 a 0,95) e o cruzamento do E2 idêntico sob os três proxies. Em outro hardware, não: todos os números vêm de uma única máquina declarada (RTX 5080 e Ryzen 7 9800X3D). Etiqueta [8.2] e link "ler a fundo · 8.3".
### [Fala]
Em outros dados, verifiquei em três. Além do adult, medi a latência num dataset pequeno e num grande, o credit_g e o cardiovascular_disease. A ordem dos 14 modelos fica estável: a correlação de postos de Spearman vai de 0,78 a 0,95. E o cruzamento do E2 é idêntico com as três medidas. Mudam os valores absolutos dos foundation models, que crescem com o contexto. Em outras máquinas, não verifiquei: tudo vem de uma única máquina declarada, com uma RTX 5080 de 16 GB e uma CPU Ryzen 7 9800X3D. Fecho as objeções e passo ao conselho.
### [Se perguntarem]
- **(A92-q20)** Quanto mudam os valores absolutos? **R:** O TabPFN vai de 840 a 45.578 microssegundos por linha, conforme o dataset; no maior, acima de 50 mil linhas de treino, ele tira a média de 4 subamostras de 8 membros. Por isso as "cinco ordens de grandeza" valem para o adult: 43.262 contra 0,33 microssegundos por linha. A dissertação dá a faixa entre datasets: de 3,5 a 5,4 ordens de grandeza. *Âncora: cap. 3, seção 3.9; cap. 4, seções 4.2 e 4.4.*
- **(A92-q20)** Como a latência foi medida? **R:** Em lote amortizado, com a mediana de 5 passagens depois de um aquecimento, cada modelo no seu dispositivo: os GBDTs em CPU, os foundation models em GPU. Não vale para serviço linha a linha, que eu não medi. *Âncora: cap. 3, seção 3.8.*
- **(A92-q20)** As ordens de grandeza entre famílias valeriam em outra máquina? **R:** Minha leitura é que sim, porque a diferença é de várias ordens de grandeza, mas isso é expectativa, não medição. A dissertação declara a sensibilidade a hardware como não medida. *Âncora: cap. 7, seção 7.4 (validade de construto).*
### [Cuidado]
- Não diga "cinco ordens de grandeza" sem "no adult". A faixa entre datasets é de 3,5 a 5,4.
- Não diga "verificado em outros dados" sem o número: são três datasets medidos.

---

# Cena 14: Conselho ao praticante

> Tempo do caminho principal: 1,7 min · 4 paradas principais · 3 de reserva
> Ideia da cena em uma frase: os resultados viram perfis de uso, cada um com uma condição verificável, uma recomendação e a evidência, e com o preço de não escolher o primeiro colocado.
> De onde venho e para onde vou: venho da cena 13, que deixou prontas as vinte objeções, e vou para a cena 15, que fecha com as respostas às três perguntas de pesquisa.

## c14 · c14-cap · P
### [Tela]
Cartela da cena: "CENA 14 · Conselho ao praticante · O que fazer, por perfil de uso?". Não há números na tela.
### [Fala]
Agora traduzo os resultados em conselho. Um perfil de uso junta uma condição que o praticante verifica, uma recomendação e a evidência dela. Não é um ranking de modelos. Num exemplo inventado, quem precisa responder em microssegundos não pergunta qual modelo é o melhor; pergunta qual cabe no orçamento. Começo pelas condições verificáveis antes de treinar.
### [Se perguntarem]
- **(A93)** De onde vem essa tabela? **R:** Da seção de conselhos da conclusão, a Tabela 7.1. Cada linha tem a condição, a recomendação e a evidência, com a seção de onde ela sai. A dissertação diz que a maioria das condições se verifica antes de treinar, e que as linhas da classe rara e da vantagem do professor pedem antes uma medição barata e declarada. *Âncora: cap. 7, seção 7.3 (Tabela 7.1).*
### [Cuidado]
- Não diga "o melhor modelo para cada caso". Diga "a recomendação que a condição admite, com a evidência ao lado".

## c14 · c14-g1 · L1 · R
### [Tela]
Título: "Seis condições verificáveis antes de treinar", com seis cartões (texto corrigido): nenhuma restrição ativa; poucos dados (n ≲ 4.000); latência de microssegundos por linha; explicações auditáveis exigidas; limite arquitetural, mais de 10 classes; regressão com decisão de cauda e orçamento de ∼10² µs/linha. Legenda nova: dez condições (relatório estendido; a tabela da versão curta tem sete), seis verificáveis antes de treinar, quatro depois de uma medição barata. Etiqueta [8.4].
### [Fala]
Uma nota de origem antes dos cartões. O filme mostra dez perfis: seis que se verificam antes de treinar e quatro que pedem uma medição barata. Os dez e essa divisão estão no relatório estendido. A Tabela 7.1 da dissertação que a banca leu tem sete linhas. Ficaram fora dela três perfis: poucos dados, métrica que inverte o vencedor e vantagem heterogênea por dataset. Os três têm base no corpo da dissertação, mas não como linha da tabela. Passo às seis condições.
### [Se perguntarem]
- **(A93)** Por que dez no filme e sete na tabela? **R:** Porque o filme segue a tabela do relatório estendido, que tem dez linhas. A versão curta condensou para sete. As três que saíram têm lastro no texto da curta: as curvas de aprendizado para poucos dados, o telco para a métrica que inverte e a análise por instância para a vantagem heterogênea. *Âncora: cap. 7, seção 7.3 (Tabela 7.1, sete linhas); cap. 4, seções 4.3 e 4.5; relatório estendido (dez linhas).*
- **(A93)** A curta fala em seis e quatro? **R:** Não. Ela diz que a maioria das condições se verifica antes de treinar e que duas linhas, a da classe rara e a da vantagem do professor, pedem antes uma medição. Na tabela de sete, isso dá cinco antes e duas depois. A divisão em seis e quatro é do relatório estendido. *Âncora: cap. 7, seção 7.3.*
### [Cuidado]
- Não diga "a dissertação tem dez perfis". Diga "a Tabela 7.1 tem sete; os dez estão no relatório estendido".

## c14 · c14-g1 · L2 · P
### [Tela]
Os seis cartões do primeiro grupo com as recomendações acesas: foundation model primeiro (TabPFN maduro, TabFM fronteira), comparado com um GBDT ajustado; TabPFN; GBDT nativo; GBDT; GBDT ou deep learning recente; aluno destilado, depois de checar o QRF. Legenda nova: "Sem restrição, FM primeiro, com um GBDT ao lado. Poucos dados, TabPFN. Microssegundos ou auditoria, GBDT. Limite arquitetural, GBDT ou DL recente. Cauda a 10² µs: o aluno, depois de checar o QRF." Etiqueta [8.4].
### [Fala]
Seis condições se conhecem antes de treinar. Sem restrição: foundation model primeiro, comparado com um GBDT ajustado. Poucos dados: TabPFN. Microssegundos ou auditoria: GBDT. Mais de dez classes: GBDT ou rede recente. Cauda a cem microssegundos: o aluno, depois do QRF. Os dez perfis estão no relatório estendido; a Tabela 7.1 tem sete linhas. Faltam quatro.
### [Se perguntarem]
- **(A93)** Qual é a evidência de "poucos dados: TabPFN"? **R:** As curvas de aprendizado: nos cinco datasets varridos, o TabPFN tem posto médio 1,0 contra 2,8 do XGBoost. Dois limites: é subamostragem dentro de cada dataset, e a varredura não incluiu o TabFM. Essa linha não está na Tabela 7.1; está no relatório estendido, com a evidência no corpo do cap. 4. *Âncora: cap. 4, seção 4.3; relatório estendido (tabela de perfis).*
- **(A93)** "Explicações auditáveis: GBDT" foi medido? **R:** Não. É uma avaliação qualitativa por família, declarada e não medida: as explicações por atribuição dos GBDTs são aceitas na prática regulada. Um ensemble de árvores não é intrinsecamente interpretável. E o aluno destilado não herda essa aceitação, porque aprende os alvos de um professor opaco. *Âncora: cap. 5, seção 5.5; cap. 7, seção 7.3.*
- **(A93)** O que é o "limite arquitetural"? **R:** Mais de dez classes. O helena, com 100, exclui os dois foundation models. Estourar o limite de linhas do contexto não é exclusão: o foundation model roda com contexto subamostrado, como neste benchmark. *Âncora: cap. 5, seção 5.5; cap. 7, seção 7.3.*
- **(A93)** Por que o aluno só "depois de checar o QRF"? **R:** Porque o QRF padrão vence o aluno em 3 de 20 datasets e custa segundos, na mesma faixa de latência. A linha diz também o que o aluno dá: retenção positiva em 16 de 20 e ganho mediano de CRPS de 1,4 a 2,8%, nada no eixo pontual. *Âncora: cap. 7, seção 7.3; cap. 6, seção 6.7.*
### [Cuidado]
- Não diga "sem restrição, use o TabFM". Diga "foundation model primeiro, comparado com um GBDT ajustado antes de adotar".

## c14 · c14-g2 · L1 · P
### [Tela]
Título: "Quatro condições, depois de uma medição barata e declarada", com quatro cartões (texto corrigido): classe rara com falso negativo caro (FM com limiar fixo, ou reotimizar o limiar do GBDT; comparar recall com precisão igualada); a métrica da aplicação inverte o vencedor (decidir pela métrica que a aplicação paga); vantagem heterogênea por dataset (escolher por dataset ou tarefa, nunca por instância; sem roteador); vantagem pequena do professor (não destilar: QRF primeiro, encolher o ensemble). Legenda nova: "Classe rara: comparar recall com precisão igualada. Se a métrica da aplicação inverte o vencedor, ela decide. Vantagem heterogênea: por dataset, nunca por instância. Vantagem pequena do professor: não destilar." Etiqueta [8.4].
### [Fala]
As outras quatro pedem uma medição barata. Classe rara com falso negativo caro: comparar recall com precisão igualada. Métrica que inverte o vencedor: ela decide. Vantagem heterogênea: por dataset, nunca por instância. Vantagem pequena do professor: não destilar. A Tabela 7.1 traz a primeira e a última; as outras duas, o relatório estendido. Resta o preço.
### [Se perguntarem]
- **(A93)** Como foi medida a linha da classe rara? **R:** Num dataset só, o amazon_employee. As acurácias de classificação ficam entre 0,943 e 0,949, indistinguíveis. Mas o recall da classe minoritária no limiar de 0,5 vai de 0,032 no XGBoost a 0,298 no TabFM, com a precisão caindo de 0,706 para 0,621. E a melhor AUC do dataset é de um GBDT. Por isso a recomendação é comparar com a precisão igualada, não escolher a família. *Âncora: cap. 7, seção 7.3; cap. 4, seções 4.1 e 4.5.*
- **(A93)** O que quer dizer "nunca por instância"? **R:** Que a vantagem de um modelo muda de dataset para dataset, e a análise linha a linha não achou um padrão que diga, para cada linha, qual modelo usar: as três hipóteses de mecanismo foram refutadas pelos critérios registrados. Então a escolha se faz por dataset ou por tarefa, sem roteador. *Âncora: cap. 4, seção 4.5.*
- **(A93)** O que é "vantagem pequena do professor"? **R:** É o portão de vantagem: só vale destilar se a vantagem relativa do professor sobre o controle passar da mediana dos 20 datasets. Abaixo disso, o conselho é testar o QRF e encolher o ensemble do professor. O limite: o portão foi verificado só na versão oráculo, medido no próprio hold-out. *Âncora: cap. 6, seção 6.9; cap. 7, seção 7.3.*
### [Cuidado]
- Não diga "para classe rara, use o TabFM". Diga "compare o recall com a precisão igualada; a linha foi medida num dataset".

## c14 · c14-g2 · L2 · R
### [Fala]
Mesma tela; sigo.

## c14 · c14-alav · R
### [Tela]
Título: "Antes de destilar, as alavancas baratas". Itens: rodar log(1+y) como diagnóstico (custa minutos e muda o regime de erro, sem resgatar); testar um QRF padrão (segundos de treino, microssegundos de serviço); medir a vantagem do professor com uma única rotulagem OOF e só destilar se ela persistir; encolher o ensemble (em california, 1 membro do TabPFN ≈ 8, a 1/7 da latência); em GPUs de 16 GB, desconfiar do último dobro de contexto (3,3×); rotular sempre fora da dobra. Etiqueta [8.4].
### [Fala]
Antes de destilar, há alavancas baratas, e a regra manda usá-las primeiro. Rodar o logaritmo do alvo como diagnóstico: custa minutos, muda o regime de erro, mas não resgatou as falhas. Testar um QRF padrão, que treina em segundos. Medir a vantagem do professor com uma única rotulagem fora da dobra, e só destilar se ela persistir. E encolher o ensemble: no california, um membro do TabPFN em vez de oito melhorou o RMSE, a um sétimo da latência. Depois disso vem o preço de não escolher o primeiro.
### [Se perguntarem]
- **(A93)** O que é rotulagem fora da dobra? **R:** O pool de treino é dividido em dobras, e cada dobra é rotulada por um professor que teve só as outras como contexto. Assim ele nunca rotula uma linha que já viu. Ela protege a calibração do aluno, não a acurácia: a cobertura fica de 0,5 a 5,1 pontos mais perto do nominal. *Âncora: cap. 6, seção 6.6.*
- **(A93)** De onde vem o 3,3 vezes do último dobro de contexto? **R:** Do relatório estendido. No year_prediction, passar de 25 mil para 50 mil linhas de contexto exige o modo de economia de memória na GPU de 16 GB e custa 3,3 vezes a latência, para um ganho marginal de acurácia. A dissertação curta não traz esse número. *Âncora: relatório estendido (fronteira de serviço e conselhos).*
- **(A93)** Encolher o ensemble é sempre bom? **R:** Não sempre. No california de alvo binarizado, um membro melhorou o RMSE de 0,2555 para 0,2521 a um sétimo da latência. No kin8nm, um membro já serve na latência do aluno, com CRPS melhor, e aí encolher resolve sem destilar. É um caso por dataset, não uma lei. *Âncora: cap. 6, seção 6.5.*
### [Cuidado]
- Não diga "o log conserta as falhas". Diga "o log é diagnóstico; na ablação, o efeito foi misto e marginal, não um resgate".

## c14 · c14-lim · P
### [Tela]
Texto: "Várias recomendações apontam de propósito para um modelo pior na métrica primária." Abaixo: abrir mão do topo custa tipicamente menos de um ponto percentual de AUC (modelos não líderes do núcleo) · a linha da classe rara foi medida em um dataset. Etiqueta [8.4].
### [Fala]
Várias recomendações apontam de propósito para um modelo pior na métrica principal. Quanto custa? No núcleo de onze modelos, em classificação binária, abrir mão do líder, o TabPFN, custa em geral menos de um ponto de AUC. Não vale contra o TabFM, e a linha da classe rara foi medida num dataset só. Agora, o encerramento.
### [Se perguntarem]
- **(A94)** "Menos de um ponto de AUC": medido como? **R:** Pelo teste bayesiano de equivalência no núcleo de 11 modelos, em classificação binária, com a região de equivalência de mais ou menos 0,01 de AUC. Pelo critério estrito, as três árvores são equivalentes ao líder, o TabPFN; pelo leniente, 8 dos 10 não líderes. "Tipicamente" quer dizer isso: no núcleo, contra o TabPFN. *Âncora: cap. 7, seção 7.3; cap. 4, seção 4.1.*
- **(A94)** Vale para qualquer modelo em qualquer dataset? **R:** Não. Numa conta minha sobre os resultados brutos, que não está escrita na dissertação, a diferença mediana para o TabPFN fica abaixo de um ponto em 8 dos 10 não líderes, mas a média é pior para algumas redes, porque há datasets em que elas caem muito. E não vale para log-loss nem RMSE, que são descritivos. *Âncora: cap. 4, seção 4.1; conta sobre `results/aggregated/test_results.csv`, não número da dissertação.*
- **(N70)** O "menos de um ponto" vale contra o TabFM? **R:** Não, e a tela restringe a frase ao núcleo. Contra o TabFM, a equivalência com o XGBoost é incerta: 0,67 da probabilidade em superioridade do TabFM e 0,33 em equivalência. Numa conta minha, fora da dissertação, a diferença mediana do TabFM para o XGBoost é de cerca de um ponto, e para as redes fica entre 1,7 e 2,6. Na geração de 2026, o que justifica abrir mão do topo é a latência, não a equivalência. *Âncora: cap. 4, seção 4.4; conta sobre `results/aggregated/test_results.csv`.*
### [Cuidado]
- Não diga "abrir mão do topo custa menos de um ponto" sem "no núcleo, contra o TabPFN". Contra o TabFM a frase não vale.
- As medianas por modelo são conta sobre o artefato, não número da dissertação; se citar, diga isso.

---

# Cena 15: Encerramento

> Tempo do caminho principal: 2,5 min · 5 paradas principais · 5 de reserva
> Ideia da cena em uma frase: as três perguntas de pesquisa recebem a resposta no tamanho certo, cada uma com o seu limite, e o trabalho fecha preso às versões, aos dados e à máquina declarados.
> De onde venho e para onde vou: venho da cena 14, que traduziu os resultados em conselho ao praticante, e termino aqui, com a remissão à versão de leitura e o agradecimento.

## c15 · c15-passos · L1 · P
### [Tela]
Cinco estações em linha, cada uma com número e limite. Empate: 8 de 10 (leniente) · 3 de 10 (estrito) [3.2]. Virada: 13 de 18 · não separado pelos testes [4.9 · 4.10]. Preço: 43.262 contra 0,33 µs/linha em adult [5.2]. Decisão: vira com 10 a 20% do peso na latência (mediana, em postos) · o fluxograma é síntese [6.5 · 6.7]. Recuperação: 16 de 20 (p ≈ 0,019) · ganho mediano de 1,4 a 2,8% [7.10]. Legenda: as cinco estações do caminho, cada uma com o número e o limite.
### [Fala]
Junto o caminho em cinco estações. Empate: 8 de 10 no critério leniente, 3 no estrito. Virada: o TabFM lidera em 13 de 18, sem separação pelos testes. Preço: 43.262 contra 0,33 microssegundos por linha, no adult. Decisão: vira com 10 a 20% do peso na latência. Recuperação: 16 de 20, com ganho modesto e cobertura fora da faixa em 10 de 20. Agora, as respostas.
### [Se perguntarem]
- **(A92-q2)** Qual das duas contagens do empate você sustenta? **R:** A do critério estrito: as três árvores, XGBoost, LightGBM e CatBoost, são praticamente equivalentes ao líder do núcleo, o TabPFN, dentro de um ponto de AUC. O 8 de 10 é do critério leniente, que a própria dissertação chama de afirmação bem mais fraca. *Âncora: cap. 4, seção 4.1.*
### [Cuidado]
- As etiquetas [3.2], [4.9], [7.10] da tela são blocos da versão de leitura, não capítulos da dissertação. Se a banca perguntar o capítulo: empate, virada e preço no cap. 4, decisão no cap. 5, recuperação no cap. 6.

## c15 · c15-passos · L2 · R
### [Fala]
Mesma tela; sigo.

## c15 · c15-passos · L3 · R
### [Fala]
Mesma tela; sigo.

## c15 · c15-rq1 · P
### [Tela]
"QP1. A máxima 'boosting sempre vence' não encontra margem de acurácia que a sustente." Abaixo: no núcleo de 11, empate em classificação binária · com a geração de 2026, um líder consistente que os testes de baixo poder não separam, e que custa cerca de cinco ordens de grandeza a mais para servir no dataset de referência. Etiqueta [8.5].
### [Fala]
A primeira: o empate de acurácia sobrevive a um protocolo rigoroso e à geração de 2026? No núcleo de onze modelos, em classificação binária, sobrevive. Com o TabFM surge um líder consistente, que os testes de baixo poder não separam, e custa cerca de cinco ordens de grandeza a mais para servir, no adult. A máxima de que o boosting sempre vence não encontra margem de acurácia que a sustente. Passo à segunda.
### [Se perguntarem]
- **(A92-q20)** As cinco ordens de grandeza valem fora do adult? **R:** O número exato vale para o adult, o dataset de referência: 43.262 microssegundos por linha para o TabFM contra 0,33 para o XGBoost. Em outros datasets a razão muda, porque a latência do foundation model cresce com o contexto: a dissertação dá de 3,5 a 5,4 ordens de grandeza. É serviço em lote amortizado, numa única máquina, declarada na dissertação; linha a linha, não medi. *Âncora: cap. 4, seções 4.2 e 4.4; cap. 3, seção 3.8.*
- **(A92-q1)** Então a máxima está refutada? **R:** A introdução diz que os resultados contradizem a máxima em dois pontos: no núcleo, o topo é um empate cujo líder já é um foundation model; e, com a geração de 2026, quem passou à frente foi o pré-treino, não o deep learning ajustado. A formulação que uso é a do cap. 4: nesta geração, ela não encontra margem de acurácia que a sustente. Não digo que o boosting perdeu: as árvores seguem equivalentes ao líder do núcleo e voltam a ser a escolha quando a latência pesa. *Âncora: cap. 1 (abertura); cap. 4, seções 4.1 e 4.6; cap. 7, seção 7.1.*
- **(A92-q1)** Por que multiclasse e regressão são só descritivas? **R:** Por poder estatístico. Com 3 datasets de multiclasse, qualquer análise fica descritiva. Com 5 de regressão, o Wilcoxon pareado bilateral tem um piso de 0,0625 para o p-valor, e nenhuma comparação cruza 5%, por aritmética, não por ausência de efeito. *Âncora: cap. 4, seção 4.1.*
### [Cuidado]
- Não diga "o boosting perdeu". Diga "a máxima não encontra margem de acurácia que a sustente"; se precisar de verbo mais forte, use o da introdução: "os resultados contradizem a máxima em dois pontos".
- Não diga "cinco ordens de grandeza" sem "no adult". A faixa entre datasets é de 3,5 a 5,4.

## c15 · c15-rq2 · P
### [Tela]
"QP2. Decidir por restrições, não por previsão do vencedor." Abaixo: o roteador aprendido falha · "foundation model primeiro" tem regret mediano zero (teto da família; a política executável, sempre TabFM, mantém a mediana zero, com média 0,080 e pior caso 1,000) · a recomendação vira com 10 a 20% do peso na latência (mediana, ranks, grade de 0,1) · o fluxograma é síntese, não política avaliada. Etiqueta [8.5].
### [Fala]
A segunda: que artefato de decisão um benchmark com poucas dezenas de datasets sustenta? Um roteador aprendido, não: falha em datasets novos. Sustenta-se decidir por restrições verificáveis antes de treinar. "Foundation model primeiro" tem regret mediano zero, mas é o teto da família. Com 10 a 20% do peso na latência, a recomendação vira. O fluxograma é síntese, não política avaliada. Passo à terceira.
### [Se perguntarem]
- **(A57)** A faixa de 10 a 20% é robusta? **R:** A direção é; a faixa exata, não. Ela é propriedade da normalização por postos e da grade de 0,1. Com normalização min-max, em grade mais fina, a virada vai para 20 a 35% do peso, na mesma direção. A normalização por postos é a que vira mais cedo. *Âncora: cap. 5, seção 5.4; cap. 7, seção 7.4.*
- **(A92-q3)** O que "falha" quer dizer para o roteador? **R:** Sob validação que deixa um dataset de fora de cada vez, ele acerta menos que a regra trivial da maioria: 0,11 contra 0,44 com 11 modelos e 0,72 contra 0,78 com 14. É um resultado negativo, reportado como tal. *Âncora: cap. 5, seção 5.2.*
- **(A92-q4)** O que é o regret mediano zero? **R:** O regret normalizado vai de zero, quando a escolha contém o melhor modelo do dataset, a um, quando é a pior. O zero de "foundation model primeiro" credita à família o melhor dos dois foundation models em cada dataset: é um oráculo dentro da família. A política executável, sempre TabFM, também tem mediana zero, mas média de 0,080 e pior caso de 1,000. *Âncora: cap. 5, seção 5.3; cap. 7, seção 7.1.*
### [Cuidado]
- Não diga "o roteador recomenda" nem "roteador validado". Diga "o roteador aprendido falha sob LODO".
- Não diga "fluxograma avaliado". Diga "o fluxograma é síntese dos estudos, não política avaliada".

## c15 · c15-rq3 · P
### [Tela]
"QP3. A forma se transfere, a média não." Abaixo: um aluno GBDT a ∼10² µs/linha retém 12 a 19% da vantagem de CRPS do professor na mediana, em 16 de 20 datasets (p ≈ 0,019 sob a correção sequencial; ganho mediano de CRPS de 1,4 a 2,8%), sob pré-condições mensuráveis antes de treinar. Etiqueta [8.5].
### [Fala]
A terceira: o que a destilação transfere em regressão? Parte da forma da distribuição; a média, não. Um aluno de árvores, a cerca de cem microssegundos por linha, retém de 12 a 19% da vantagem de CRPS do professor, na mediana, e vence o controle em 16 de 20. O ganho é modesto: 1,4 a 2,8%. Os limites: a cobertura do aluno fica fora da faixa em 10 de 20, um professor, só regressão, e uma regra sem teste fora da amostra.
### [Se perguntarem]
- **(A70)** Qual é a força estatística do 16 de 20? **R:** O teste de sinal dá p de cerca de 0,019 depois da correção sequencial, porque o teste foi fixado numa leitura intermediária, com 15 datasets. Re-sintonizados os dois braços, o placar fica em 16 de 20, mas a magnitude cai pela metade: o ganho mediano vai de 2,8 para 1,4%. *Âncora: cap. 6, seções 6.2 e 6.4.*
- **(A77)** As "pré-condições mensuráveis antes de treinar" são uma regra validada? **R:** Não. A pré-condição central é o portão de vantagem: o professor precisa ter vantagem sobre o controle acima da mediana dos 20 datasets. Ele é calculado antes de treinar o aluno, mas foi verificado só na versão oráculo, medida no próprio hold-out. A versão que um praticante calcularia, fora da dobra, não foi avaliada, e a regra nasceu nos mesmos 20 datasets. *Âncora: cap. 6, seção 6.9; cap. 1, seção 1.4.*
- **(A92-q19)** E a calibração do aluno? **R:** A H2 pedia CRPS e cobertura juntos e não se confirma como conjunção: a cobertura fica dentro de cinco pontos do nominal em 10 de 20 datasets. Um passo de calibração no estilo conformal aproximou a cobertura do nominal num piloto de 5 datasets. *Âncora: cap. 6, seções 6.4 e 6.6.*
### [Cuidado]
- Não diga "a vantagem do professor passa para o aluno". Diga "parte da vantagem distribucional: 12 a 19% na mediana".
- Não diga "aluno de microssegundos". Diga "cerca de cem microssegundos por linha".
- Não diga "primeira destilação de foundation model tabular".

## c15 · c15-repo · R
### [Tela]
"Todo número desta apresentação remonta a um artefato versionado." Abaixo: github.com/Gvascons/master-thesis · versões fixadas · hipóteses registradas · erratas públicas. Etiqueta [8.5].
### [Fala]
Todo número desta apresentação remonta a um artefato versionado no repositório público: código, configurações, resultados brutos de cada célula e documentos de registro. Cada tentativa de busca recebe uma semente derivada da semente global 42, e cada experimento grava um hash do dataset, uma impressão digital que denuncia qualquer mudança silenciosa nos dados. Correções entram por retificação, sem reescrever o histórico. Dois limites: os pesos dos foundation models são externos e não comerciais, e os tempos valem para a minha máquina. Em síntese, ficam três peças.
### [Se perguntarem]
- **(A96-b)** Dá para reproduzir? O que está no repositório? **R:** Estão o código, as configurações versionadas, as dependências fixadas, os resultados brutos das 250 células, os CSVs agregados de análise, os resultados da destilação e os documentos de registro: pré-registros e erratas. Não estão os dados brutos, que se baixam do OpenML pelos identificadores fixados, nem os pesos dos foundation models, que são externos e não comerciais. Tempos e latências não se prometem em outro hardware. Houve um teste involuntário: a execução duplicada do kin8nm reproduziu o pipeline de destilação com números idênticos. *Âncora: cap. 3, seções 3.4 e 3.8; cap. 1, seção 1.4; `docs/errata-diamonds-kin8nm.md`.*
- **(G-I5)** Os dois relatórios técnicos foram revisados por pares? **R:** Não. São dois relatórios em inglês, públicos no repositório, sem revisão por pares, e a dissertação diz isso com essas palavras. Ela é o texto de referência e declara o que é novo em relação a eles: o E2, os resultados por dataset do E1 e a análise de complementaridade por instância. *Âncora: cap. 1, seção 1.5.*
- **(A96-c)** Qual foi a sua contribuição pessoal, e qual o papel de ferramentas de IA? Variantes prováveis: "Uma IA escreveu esta dissertação?"; "O que você fez e o que a ferramenta fez?"; "Como garante que os números não foram gerados por um modelo de linguagem?"; "A revisão adversarial automatizada substitui revisão humana?"; "O código é seu?". **R:** [RESPOSTA DO AUTOR] Fatos disponíveis hoje, para o autor decidir o que dizer: existe na versão curta o arquivo `pretext/declaracao-ia.tex`, marcado como tradução provisória, com redação sujeita à decisão do autor. O texto provisório declara uso de assistência de IA (Claude, Anthropic) como ferramenta de apoio, sob direção e revisão contínuas do autor, em redação assistida a partir dos resultados, roteiros e decisões dele; implementação assistida de código de experimento e análise; conferências cruzadas datadas entre números do texto e artefatos; apoio às buscas bibliográficas e às verificações de novidade; organização de material de apresentação. Atribui ao autor o desenho da pesquisa, as hipóteses, as decisões metodológicas, a escolha do que reportar, inclusive os negativos, e a validação final de cada afirmação. Registra uma revisão adversarial automatizada em 23/11/2026, em sessão independente, com cerca de 400 checagens. Afirma que nenhum resultado experimental foi gerado por modelo de linguagem e que parte dos commits registra a coautoria da ferramenta. Pendência registrada: a declaração para em 23/11 e não cobre a versão condensada nem a revisão de linguagem. Contagem no clone local em 07/12/2026, não conferida no remoto: 297 commits entre 20/01/2026 e 30/11/2026, dos quais 187 com a linha de coautoria da ferramenta. A dissertação lista cinco contribuições e não tem uma seção de contribuição pessoal separada da declaração. *Âncora: `dissertacao-en-short/pretext/declaracao-ia.tex`; cap. 1, seção 1.4; histórico do repositório.*
### [Cuidado]
- Não diga "qualquer um reproduz tudo". Diga "o protocolo é público, com sementes, artefatos e erratas versionados; pesos externos e hardware limitam a reprodução exata".
- O README do repositório está desatualizado em relação à dissertação (comandos com `python` direto, `results/raw` descrito como ignorado, perguntas de pesquisa antigas). Uma banca que abrir o repositório verá isso primeiro; atualizar é decisão do autor.
- As predições por instância dos foundation models (`results/complementarity/preds_*.parquet`) não estão versionadas hoje; os agregados da complementaridade estão. Não diga "todas as predições estão no repositório".

## c15 · c15-prod · R
### [Tela]
"Três peças, todas datadas." Abaixo: um benchmark da geração 2026, com os eixos de custo medidos nas mesmas condições que a acurácia · um arcabouço de restrições cujo componente aprendido foi avaliado fora da amostra, com o ponto de inversão por custo localizado · uma regra para decidir quando destilar a distribuição preditiva, derivada dos mesmos experimentos, sem teste fora da amostra · as três dependem das versões, dos datasets e do hardware declarados. Etiqueta [8.5].
### [Fala]
Em síntese, ficam três peças, todas datadas. Um benchmark da geração de 2026, com o custo medido nas mesmas condições que a acurácia. Um arcabouço de restrições cujo componente aprendido foi avaliado fora da amostra, e falhou, com o ponto de inversão por custo localizado. E uma regra de quando destilar a distribuição, derivada dos mesmos experimentos e ainda sem teste fora deles. As três dependem das versões, dos datasets e do hardware declarados. O que fica armado vem a seguir.
### [Se perguntarem]
- **(A96-d)** O que você faria diferente? **R:** (Sugestão; o autor decide.) Quatro coisas, todas já escritas como limitação. Conferir nome, identificador e formato de cada dataset no dia em que a configuração foi criada, o que teria evitado os dois erros de rótulo. Fixar antes de olhar os resultados o raio de equivalência, os cortes bayesianos e o teste de sinal da destilação. Incluir desde o desenho um braço com professor sem pré-treino. E considerar o TabPFN-3 e o TabICLv2, que já existiam quando fechei o elenco. *Âncora: cap. 3, seção 3.9; cap. 6, seções 6.2 e 6.10; cap. 7, seção 7.4; `docs/errata-diamonds-kin8nm.md`; `docs/errata-datasets-core-regressao.md`. A resposta é montada com limitações declaradas; a dissertação não tem a pergunta.*
### [Cuidado]
- Não diga "o arcabouço foi validado". Diga "o componente aprendido foi avaliado fora da amostra e falhou".
- Na resposta de A96-d, evite "nenhuma dessas mudaria o que medi": os números reportados são os medidos, mas não se sabe o que mudaria nas conclusões, por exemplo com um professor mais forte.

## c15 · c15-futuro · R
### [Tela]
"O que fica armado." Itens: professores mais novos (TabPFN-3 e 3.5): a retenção cresce com o professor, e o negativo pontual resiste? · conformal como complemento e competidor · quantização da atenção como quarto braço da fronteira · regret com preferências elicitadas de praticantes · KANs com ajuste dedicado e otimizador original (relatório estendido) · benchmark vivo, ao estilo TabArena. Etiqueta [8.5].
### [Fala]
O que fica armado. Primeiro, repetir a destilação com professores mais novos, o TabPFN-3 e o 3.5, para ver se a retenção cresce com a força do professor e se o negativo da média resiste. Depois, a predição conformal em dois papéis: complemento, sobre o aluno, além do piloto de cinco datasets; e competidor, sobre o próprio professor, com cobertura garantida à latência dele. Por fim, quantização da atenção, preferências elicitadas de praticantes e um benchmark vivo. Termino na tela final.
### [Se perguntarem]
- **(A95)** Por que os professores mais novos vêm primeiro? **R:** A dissertação lista nessa ordem, sem justificar a ordem. Minha leitura é que esse item ataca a limitação mais forte da destilação: usei um único professor, o TabPFN-2.5. Jeong e colegas relatam ganhos pontuais com professores mais novos, sob outra receita, o que sugere que o resultado pode depender da versão. Não afirmo que o TabPFN-3 aumentaria a retenção: isso não foi medido. *Âncora: cap. 7, seção 7.5; relatório estendido (justificativa dos itens).*
- **(A95)** O que quer dizer "conformal como complemento e competidor"? **R:** Complemento: aplicado sobre o aluno, o passo no estilo conformal aproximou a cobertura do nominal, num piloto de 5 datasets, com o CRPS essencialmente inalterado, e a dissertação lê destilar e conformalizar como complementares. Competidor: aplicado sobre o próprio professor, a predição conformal dá cobertura com garantia, sem aluno nenhum, mas na latência do professor. Comparar as duas rotas é o trabalho futuro. O título "complemento e competidor" é do relatório estendido. *Âncora: cap. 6, seção 6.6; cap. 7, seção 7.5; relatório estendido.*
- **(A95)** A garantia da predição conformal vale linha a linha? **R:** Não. É contexto da literatura, não resultado meu: a predição conformal dividida garante cobertura na média sobre todas as linhas, a cobertura marginal, supondo que os dados de calibração e de teste sejam permutáveis. Ela ajusta a largura do intervalo; não torna a distribuição mais nítida. E o meu piloto não herda essa garantia formal: o código aplica uma correção por nível de quantil, sem o termo n+1. *Âncora: cap. 2, seção 2.4 (a dissertação cita a referência padrão); cap. 6, seção 6.6.*
- **(A96-a)** Por que estes 18 datasets e não um benchmark padrão como o TabArena? **R:** A lacuna que ocupo não é de largura: o TabArena cobre mais datasets, e a dissertação diz isso. O que busquei foi profundidade por célula: seleção separada da medição, inferência frequentista e bayesiana e custo medido no mesmo protocolo, incluindo os modelos de 2026 e as KANs. Os 18 cobrem as três tarefas, tamanhos de cerca de mil a 581 mil linhas, dados numéricos, mistos e um categórico de alta cardinalidade, e desbalanceamento de 1 para 1 até cerca de 16 para 1 nas binárias, e de 103 para 1 no covertype. O preço é poder baixo, com 10, 3 e 5 datasets por tarefa. Por que não rodar o meu protocolo na seleção do TabArena, a dissertação não discute: é limitação de validade externa. *Âncora: cap. 3, seção 3.2; cap. 2, seção 2.7; cap. 7, seções 7.4 e 7.5.*
### [Cuidado]
- "KANs com ajuste dedicado e otimizador original" não está na lista de trabalhos futuros da curta; está no relatório estendido. A curta lista cinco itens.
- Não invente motivo para não usar o TabArena (custo de GPU, por exemplo). A dissertação não dá motivo.
- Não diga "o conformal garante a cobertura do aluno". Diga "no piloto, um passo no estilo conformal aproximou a cobertura do nominal; a garantia formal é do método padrão, não do piloto".

## c15 · c15-fim · P
### [Tela]
Tela final: "versão de leitura: a matemática completa e os limites" e "voltar ao início". Texto: a versão de leitura traz os widgets interativos (o slider do E2, a ROPE, o quadro de hipóteses com filtros, as reversões condicionais e o diagnóstico das derrotas), bloco a bloco. Legenda: "Obrigado."
### [Fala]
Na acurácia, a máxima não encontrou margem que a sustente; o novo líder é consistente, mas não separado pelos testes, e caro para servir. Na decisão, sustentam-se restrições, porque prever o vencedor falhou fora da amostra. Na destilação, passa parte da forma da distribuição, não a média. São respostas datadas, presas às versões, aos dados e à máquina que declarei. Obrigado.
### [Se perguntarem]
- **(A96-d)** Se começasse hoje, o que mudaria? **R:** (Sugestão; o autor decide.) A resposta preparada está na parada c15-prod: conferir a identidade dos datasets no primeiro dia, fixar critérios antes de olhar, um braço com professor sem pré-treino e os professores que já existiam no fechamento do elenco. *Âncora: ver c15-prod.*
### [Cuidado]
- Não termine com "provamos que" nem com adjetivos de impacto. Termine com o limite: "respostas datadas, presas às versões, aos dados e à máquina declarados".

---

# Glossário falado

> Anexo do roteiro falado. Fonte única: `GLOSSARIO-UNICO.md` (108 termos em 8 temas, na mesma ordem).
> Cada termo traz a definição para dizer em voz alta, a linha de onde aparece e a fonte (copiadas do glossário único) e, onde ajuda, um exemplo do próprio trabalho com o item do banco e a âncora.
> Numeração de capítulos: a do PDF da dissertação curta. "Relatório estendido" é a versão longa. O que está marcado como contexto é literatura, não resultado meu.

## 1. Dados e métricas

### célula

Uma célula é um par de modelo e dataset: um modelo treinado, ajustado e medido numa tabela. Seriam 14 vezes 18, ou 252 células possíveis; eu medi 250.

*Onde aparece: cena 0. Fonte: cap. 4 (abertura); Apêndice A. Marca: dissertação [G01].*

### exclusão estrutural

É uma célula que não existe por limite nativo do modelo, que eu declaro e nunca preencho. No meu caso são o TabPFN e o TabFM no helena, que tem 100 classes contra o limite de 10 herdado do pré-treino.

*Onde aparece: cena 0. Fonte: cap. 3, seções 3.3 e 3.9; cap. 4 (abertura). Marca: dissertação [G02].*

### hold-out (o cofre)

É o cofre: os 20% de cada dataset que eu separo antes de tudo, com semente 42. Nenhuma etapa de seleção vê esses dados, e todo número final é medido ali.

*Onde aparece: cena 1. Fonte: cap. 3, seção 3.4; glossário da dissertação. Marca: dissertação.*

### pool e dobras

O pool são os 80% de desenvolvimento, e as dobras são fatias do pool. Três dobras internas escolhem os hiperparâmetros e cinco externas reavaliam com eles fixos; nenhum número que eu reporto vem das dobras.

*Onde aparece: cena 3. Fonte: cap. 3, seção 3.4; glossário da dissertação. Marca: dissertação [A13, A14].*

### ROC-AUC

É a área sob a curva ROC, a característica de operação do receptor: a chance de um positivo sorteado receber nota maior que um negativo sorteado. Ela só olha a ordenação e ignora a calibração.

*Onde aparece: cena 3. Fonte: cap. 2, seção 2.1; cap. 3, seção 3.6. Marca: dissertação [A08, A09].*

Exemplo do trabalho: Por isso o empate binário do meu benchmark é um empate de ordenação: qual família entrega probabilidades mais confiáveis, eu não medi (banco A6, A99; cap. 2, seção 2.1).

### log-loss

É a perda logarítmica: pune o erro e também a confiança mal calibrada das probabilidades. É a minha métrica primária na multiclasse, porque vale para qualquer número de classes.

*Onde aparece: cena 3. Fonte: cap. 2, seção 2.1; cap. 3, seção 3.6. Marca: dissertação [N-A1-09].*

Exemplo do trabalho: Na binária ela é métrica secundária: é reportada, mas não ordena modelos (banco A6, A99; cap. 3, seção 3.6).

### RMSE

É a raiz do erro quadrático médio, root mean squared error em inglês, medida na unidade do alvo. É a métrica primária da regressão.

*Onde aparece: cena 3. Fonte: cap. 3, seção 3.6. Marca: dissertação.*

### R² (coeficiente de determinação)

É a fração da variância do alvo que o modelo explica, comparado a prever sempre a média: um é perfeito, zero é igual à média, e no teste pode ficar negativo, quando o modelo é pior que prever a média. Na tese é secundário. No mesmo teste, ele ordena os modelos do mesmo jeito que o RMSE.

*Onde aparece: cena 3 (reserva c3-r-r2). Fonte: cap. 2, seção 2.1; cap. 3, seção 3.6; definição: contexto. Marca: dissertação (secundário) [F16].*

### escore de Brier

É a média, sobre os casos, de probabilidade prevista menos resultado, ao quadrado, com o resultado valendo zero ou um; menor é melhor. Na tese ele aparece por um caminho só: no california de alvo binarizado, o erro quadrático médio de um regressor é exatamente o escore de Brier, e o RMSE é a raiz dele.

*Onde aparece: cena 3 (reserva c3-r-brier) e verbete "california (alvo binarizado)". Fonte: cap. 3, seção 3.2 (nota de identidade); `docs/errata-datasets-core-regressao.md`; a definição é contexto da literatura. Marca: dissertação [A10].*

Exemplo do trabalho: Não cito valores de Brier por modelo, porque vêm de arquivos não versionados; uso os RMSE de `results/aggregated/test_results.csv` (A10; cap. 3, seção 3.2).

### limiar, recall e acurácia balanceada

O limiar é o corte que transforma a nota em decisão, e pertence à aplicação. O recall é a fração dos positivos reais que o modelo encontra, e a acurácia balanceada é a média do recall das duas classes.

*Onde aparece: cena 3. Fonte: cap. 3, seção 3.6; cap. 4, seções 4.3 e 4.5. Marca: dissertação [A08, A30, A45].*

### rank médio

É a posição média do modelo entre os concorrentes, dataset a dataset. Ele depende de quem está na comparação: o TabPFN tem 3,2 entre 11 modelos e 4,2 entre 14.

*Onde aparece: cena 3. Fonte: cap. 2, seção 2.5; cap. 4, seções 4.1 e 4.4. Marca: dissertação [N-A1-07].*

### california (alvo binarizado)

Por um erro de identidade achado em auditoria, em 19 de outubro de 2026, a variante usada tem alvo zero ou um. O RMSE ali é a raiz do escore de Brier; os postos valem, e há sempre a versão dos resultados sem esse dataset.

*Onde aparece: cena 9 (pergunta provável desde cena 3). Fonte: cap. 3, seção 3.2 (nota de identidade); cap. 6. Marca: dissertação [A10].*

Exemplo do trabalho: É nele que o professor cobre 0,951 contra um nominal de 0,80, e o aluno 0,596 (banco A6, A98; relatório estendido).

### codificação ordinal e one-hot

Na codificação ordinal, cada categoria vira um inteiro; é a que uso para árvores e foundation models. Na one-hot, cada categoria vira uma coluna de zero ou um; é a que uso para redes, com teto de 50: as 49 categorias mais frequentes e um balde.

*Onde aparece: cena 3. Fonte: cap. 3, seção 3.5. Marca: dissertação [A12].*

### complementaridade por instância

É a comparação, linha a linha do hold-out, entre um foundation model e o XGBoost: onde os dois concordam e quem acerta quando discordam.

*Onde aparece: cena 1. Fonte: cap. 4, seção 4.5. Marca: dissertação [G21, A43].*

### franja

São as instâncias em que os dois modelos dão respostas diferentes; nas tarefas binárias, exatamente um deles acerta. A franja vai de 0,6 a 15,5% por dataset.

*Onde aparece: cena 6. Fonte: cap. 4, seção 4.5. Marca: dissertação [A43, N-A2-11].*

### saldo por mil

São os acertos líquidos do foundation model contra o XGBoost a cada mil instâncias. Saldo positivo favorece o foundation model.

*Onde aparece: cena 6. Fonte: cap. 4, seção 4.5. Marca: dissertação [A43].*

### CTR23

É a suíte de regressão OpenML-CTR23. Dela vêm 15 dos 20 datasets da destilação, escolhidos por uma regra de tamanho: de 3 mil a 100 mil linhas.

*Onde aparece: cena 9. Fonte: cap. 3, seção 3.2; lista de siglas da dissertação. Marca: dissertação [A60].*

## 2. Modelos

### GBDT

São árvores de decisão com gradient boosting, em inglês gradient-boosted decision trees: um comitê de árvores treinado em sequência. No meu trabalho são o XGBoost, o LightGBM e o CatBoost.

*Onde aparece: cena 1. Fonte: cap. 2, seção 2.2. Marca: dissertação.*

### árvore de decisão

É um modelo que prevê com perguntas simples, uma coluna e um limiar por vez, até chegar a uma folha que guarda a previsão. Ela é construída de cima para baixo, corte a corte, por busca gulosa.

*Onde aparece: cena 1. Fonte: cap. 2, seção 2.2; busca gulosa: relatório estendido, cap. 2. Marca: dissertação [G04, G05].*

### impureza de Gini

Mede o quanto as classes estão misturadas num grupo, e vale zero quando o grupo é puro. É o critério de corte da árvore isolada, e na regressão o equivalente é a redução de variância; não é o critério do XGBoost. Isto é contexto da literatura, não resultado meu.

*Onde aparece: cena 2 (fora da tela). Fonte: relatório estendido, cap. 2; contexto: Breiman et al. (1984). Marca: contexto [G07].*

### histograma de atributo

É agrupar os valores de uma coluna em faixas e testar cortes só nas fronteiras das faixas. Nas versões que usei é o padrão do XGBoost, com 256 faixas, e do LightGBM, com 255. O número de faixas vem da documentação oficial, não da dissertação.

*Onde aparece: cena 2. Fonte: cap. 2, seção 2.2 (registra os histogramas dos dois); contexto: documentação oficial do XGBoost e do LightGBM, lida em 07/12/2026. Marca: contexto [G08].*

### gradiente, hessiana e ganho

Gradiente e hessiana são a primeira e a segunda derivadas da perda na previsão atual. O ganho é quanto a perda regularizada cai ao dividir um nó, e o XGBoost fica com o corte de maior ganho. Isto é contexto da literatura, não resultado meu.

*Onde aparece: cena 2 (fora da tela). Fonte: contexto: Chen e Guestrin (2016). Marca: contexto [G-C2].*

### viés e variância

Viés é errar por simplicidade, como a árvore rasa, que erra sempre do mesmo jeito. Variância é errar por instabilidade, como a árvore funda, que muda muito se os dados mudam um pouco.

*Onde aparece: cena 2 (fora da tela). Fonte: cap. 2, seção 2.2. Marca: dissertação [G-C3].*

### bagging e boosting

Bagging é a média de árvores fundas treinadas em paralelo, e reduz a variância. Boosting é a soma de árvores rasas em sequência, cada uma corrigindo o erro acumulado, e reduz o viés. O boosting está na dissertação; o bagging é contexto da literatura.

*Onde aparece: cena 0 (boosting). Fonte: cap. 2, seção 2.2 (boosting); bagging: relatório estendido; contexto: Hastie et al. (2009). Marca: dissertação (boosting), contexto (bagging) [A02].*

### taxa de aprendizado (ν) e parada antecipada

A taxa de aprendizado, a letra grega nu, é o passo pequeno que multiplica a correção de cada árvore nova. A parada antecipada interrompe o treino quando a validação, tirada do pool, fica 50 rodadas sem melhorar.

*Onde aparece: cena 2. Fonte: cap. 2, seção 2.2; cap. 3, seção 3.4. Marca: dissertação [G-C3, N-G1-05].*

### transformação monótona

É uma mudança de escala que preserva a ordem dos valores, como o logaritmo. A árvore só usa a ordem, e por isso normalizar colunas é irrelevante para ela.

*Onde aparece: cena 2 (fora da tela). Fonte: cap. 2, seção 2.2. Marca: dissertação [G-C3].*

### sobreajuste

É ajustar o ruído da amostra: o treino vai bem e o teste vai mal. Capturar um salto verdadeiro da regra não é sobreajuste, é acertar. Isto é contexto da literatura, não resultado meu.

*Onde aparece: cena 1 (fora da tela). Fonte: contexto: Hastie et al. (2009). Marca: contexto [G17].*

### viés indutivo

São as suposições que o modelo traz antes de ver os dados e que o deixam generalizar. Elas ajudam quando combinam com o dataset e atrapalham quando não combinam. A dissertação usa o termo sem definir; esta é a definição de uso corrente.

*Onde aparece: cena 6. Fonte: cap. 4, seção 4.6 (usa o termo sem definir); definição de uso corrente. Marca: contexto [A46].*

### função-alvo irregular

É quando a regra que liga as colunas à resposta tem saltos e degraus, em vez de ser suave. Para a árvore, um degrau custa um único corte; a rede tende a arredondá-lo. Isto é contexto da literatura, não resultado meu.

*Onde aparece: cena 1. Fonte: cap. 2, seção 2.7; contexto: Grinsztajn et al. (2022). Marca: contexto [G12, G14, G16].*

### atributo não informativo e invariância a rotação

Atributo não informativo é a coluna que não ajuda a prever, e a árvore não a escolhe. Invariância a rotação é tratar qualquer mistura das colunas como equivalente: a MLP faz isso, a árvore não. Isto é contexto da literatura, não resultado meu.

*Onde aparece: cena 1. Fonte: cap. 2, seção 2.7 (o primeiro); contexto: Grinsztajn et al. (2022). Marca: contexto [G12, G15, G-C5].*

### MLP e expressividade

A MLP é o perceptron multicamadas, a rede densa de pesos e ativações fixas. Expressividade é o conjunto de funções que o modelo consegue representar; existir a solução não garante que o treino a encontre. A MLP está na dissertação; a aproximação universal é contexto da literatura.

*Onde aparece: cena 2. Fonte: cap. 2, seção 2.2; contexto: Hornik et al. (1989). Marca: dissertação (MLP), contexto (aproximação universal) [A05].*

### KAN

É a rede de Kolmogorov-Arnold: cada ligação aplica uma curva aprendida ao número que passa, e o neurônio só soma. O TabKAN é a variante com polinômios de Chebyshev.

*Onde aparece: cena 1. Fonte: cap. 2, seções 2.2 e 2.7. Marca: dissertação [G22 a G27].*

### núcleo de 11 e extensão de 2026

O núcleo são os 11 modelos da primeira fase: 3 GBDTs, 7 redes e o TabPFN. A extensão são o TabFM, a KAN e o TabKAN, incluídos em julho de 2026; o corte segue a ordem de entrada.

*Onde aparece: cena 2. Fonte: cap. 3, seção 3.3; cap. 4. Marca: dissertação [A06].*

## 3. Protocolo e estatística

### validação cruzada aninhada

É refazer a busca de hiperparâmetros dentro de cada dobra de teste. Eu não usei: no meu protocolo a busca roda uma vez, e quem protege a medição é o hold-out.

*Onde aparece: cena 3. Fonte: cap. 3, seções 3.4 e 3.9. Marca: dissertação [A14].*

### Optuna, TPE e MedianPruner

O Optuna conduz a busca de hiperparâmetros. O TPE, estimador de Parzen em árvore, propõe a próxima tentativa perto das que foram boas, e o MedianPruner corta cedo a tentativa que está pior que a mediana das anteriores. O uso está na dissertação; a definição do TPE é contexto da literatura.

*Onde aparece: cena 3. Fonte: cap. 3, seção 3.4; definição do TPE: contexto, Akiba et al. (2019). Marca: dissertação (uso), contexto (TPE) [A15].*

### orçamento de busca

É o número de tentativas de ajuste: 100 para GBDTs, 25 para redes e zero para foundation models. Uma tentativa é uma configuração avaliada nas três dobras internas.

*Onde aparece: cena 3. Fonte: cap. 3, seção 3.4. Marca: dissertação [A16].*

### hipótese nula

É um mundo de referência em que não há diferença nenhuma. O teste calcula quão estranho seria, nesse mundo, o resultado que eu observei.

*Onde aparece: cena 3 (reserva c3-r-pvalor). Fonte: cap. 2, seção 2.5. Marca: dissertação [F07].*

### p-valor

É a chance, supondo certos a hipótese nula e o modelo do teste, de um resultado tão ou mais extremo que o observado. Não é a probabilidade de a hipótese ser verdadeira e não diz o tamanho do efeito. Exemplo inventado: 16 caras em 20 lances de moeda justa têm chance de cerca de 0,006.

*Onde aparece: cena 3 (reserva c3-r-pvalor). Fonte: cap. 2, seção 2.5; contexto: Wasserstein e Lazar (2016). Marca: contexto [F08, F10].*

### teste de Friedman

É o teste que pergunta se as diferenças entre os ranks médios de vários modelos são acaso, e supõe datasets independentes. A correção de Iman-Davenport é a versão menos conservadora para poucos datasets.

*Onde aparece: cena 3. Fonte: cap. 2, seção 2.5; contexto: Demšar (2006). Marca: dissertação [A17].*

Exemplo do trabalho: No núcleo de 11 modelos, em 10 datasets binários, o Friedman rejeita: qui-quadrado de 31,3 e p de 5,2 vezes dez elevado a menos quatro (banco A6, A103; cap. 4, seção 4.1).

### Nemenyi e diferença crítica

É o pós-teste de todos os pares. A diferença crítica, CD, é a distância mínima de ranks para separar dois modelos: 4,77 com 11 modelos e 6,27 com 14. No diagrama, estar sob a mesma barra quer dizer não separados, e não iguais.

*Onde aparece: cena 3. Fonte: cap. 2, seção 2.5; cap. 4, seções 4.1 e 4.4. Marca: dissertação [A18, A25].*

### Wilcoxon pareado e piso do p-valor

É o teste de postos com sinal para dois modelos nos mesmos datasets: usa o lado de cada diferença e também a ordem das magnitudes, enquanto o teste de sinal usa só o lado. Com N datasets, o menor p bilateral é 2 dividido por 2 elevado a N: com N igual a 5 dá 0,0625, e rejeitar a 5% é impossível.

*Onde aparece: cena 3. Fonte: cap. 2, seção 2.5; cap. 3, seção 3.7. Marca: dissertação [A19].*

Exemplo do trabalho: É por isso que a multiclasse, com N igual a 3, e a regressão, com N igual a 5, são descritivas (banco A6, A103; cap. 3, seção 3.7).

### correção de Holm

É um ajuste para vários testes lidos juntos: ordeno os p-valores, comparo o menor com alfa dividido pelo número de testes, o seguinte com alfa dividido por um a menos, e assim por diante; no primeiro que não passa, paro, e dali em diante nada é rejeitado. A forma equivalente é o p ajustado: com 91 pares e dez datasets, 91 vezes 2 sobre 1.024 dá cerca de 0,178, e nenhum par poderia rejeitar.

*Onde aparece: cena 6. Fonte: cap. 2, seção 2.5; cap. 4, seção 4.4 (o 0,178); cap. 7 (multiplicidade). Marca: dissertação [A86].*

### teste bayesiano de postos com sinal

Estima a probabilidade de a diferença entre dois modelos cair dentro da faixa de equivalência, à esquerda ou à direita dela. Ele parte de uma pseudo-observação em zero, de peso 0,6.

*Onde aparece: cena 3. Fonte: cap. 2, seção 2.5; cap. 3, seção 3.7. Marca: dissertação [A20].*

Exemplo do trabalho: Essa pseudo-observação puxa resultados de N pequeno para a equivalência, e eu declaro isso (banco A6, A103; cap. 2, seção 2.5).

### ROPE

É a região de equivalência prática, region of practical equivalence: a faixa de diferenças que trato como irrelevantes, aqui mais ou menos 0,01 de AUC. É uma convenção declarada, não pré-registrada, e há análise de sensibilidade em 0,005 e 0,02.

*Onde aparece: cena 3. Fonte: cap. 2, seção 2.5; glossário da dissertação. Marca: dissertação [A21].*

### critério leniente e estrito

No critério leniente, a equivalência é mais provável que as duas alternativas somadas, e isso vale para 8 de 10 modelos. No estrito, a equivalência é a região mais provável em 95% das amostras da posterior, e isso vale para 3 de 10, os GBDTs.

*Onde aparece: cena 3. Fonte: cap. 4, seção 4.1. Marca: dissertação [A26].*

### intervalo de confiança, de credibilidade e de predição

O de confiança é frequentista: o procedimento cobre o valor verdadeiro de um parâmetro numa fração fixada das repetições. O de credibilidade é bayesiano: a faixa onde o parâmetro está com certa probabilidade posterior. O de predição é sobre a próxima observação, não sobre um parâmetro. O 0,67 do TabFM não é nenhum dos três, nem um p-valor: é a probabilidade posterior de a diferença cair na região de superioridade. O intervalo central de 80% do aluno é de predição.

*Onde aparece: cenas 3, 6 e 9. Fonte: cap. 3 (intervalos do hold-out); cap. 4, seção 4.4 (o 0,67); cap. 2, seção 2.4 e cap. 6, seção 6.4 (intervalo de 80%); as definições gerais são contexto da literatura. Marca: contexto [A20, A71].*

### d de Cohen pareado

É um tamanho de efeito: a diferença média entre dois modelos dividida pelo desvio-padrão das diferenças entre datasets. O d de 0,68 do TabFM contra o XGBoost seria moderado pela convenção de Cohen, que é contexto da literatura; a dissertação não classifica o 0,68.

*Onde aparece: cena 3. Fonte: cap. 2, seção 2.5; cap. 4. Marca: dissertação [A22].*

### η² sobre ranks

O eta ao quadrado sobre ranks é a fração da variação das posições explicada pela família, 0,20, pelo modelo dentro da família, 0,11, e pelo resíduo, 0,69. O resíduo junta interação e ruído.

*Onde aparece: cena 3. Fonte: cap. 4, seção 4.1. Marca: dissertação [A22, A27].*

### coeficiente de Spearman

Mede se duas ordenações concordam: 1 é a mesma ordem, zero é nenhuma relação. Usei para a ordem de latência entre datasets, que fica entre 0,78 e 0,95.

*Onde aparece: cena 7. Fonte: cap. 3, seção 3.9; cap. 4, seção 4.2. Marca: dissertação [N-A3-10].*

### teste de McNemar

É um teste pareado sobre as instâncias em que exatamente um dos dois modelos acerta. Ele pergunta se a divisão entre os dois poderia ser meio a meio.

*Onde aparece: cena 6. Fonte: cap. 4, seção 4.5. Marca: dissertação [A43].*

### teste de sinal e desenho sequencial

O teste de sinal conta em quantos datasets a diferença é positiva, 16 de 20 no meu caso, sem olhar a magnitude. O desenho sequencial é a correção por eu ter olhado os dados com 15 datasets: o p vai de 0,006 para 0,0189.

*Onde aparece: cena 9. Fonte: cap. 6, seções 6.2 e 6.4. Marca: dissertação [A67].*

### bootstrap

É reamostrar com reposição os dados que se tem, para ver quanto uma estatística varia. No trabalho há dois: um sobre as linhas de teste e outro sobre os 20 datasets.

*Onde aparece: cena 9. Fonte: cap. 3 (intervalos do hold-out); relatório estendido (intervalo da retenção mediana). Marca: dissertação [A13, A68].*

### validade interna, externa e de construto

A validade interna pergunta se o desenho explica o resultado no lugar do modelo. A externa pergunta se o resultado vale fora destes dados, máquinas e versões, e a de construto pergunta se o número mede o conceito que se diz medir. A dissertação usa os rótulos sem definir; a definição é contexto da literatura.

*Onde aparece: cena 12. Fonte: cap. 7 (usa os rótulos sem definir); contexto: Shadish, Cook e Campbell (2002). Marca: contexto [A87].*

### refutada e não confirmada

Refutada quer dizer que o critério registrado foi aplicado e a hipótese não o cumpriu; não quer dizer "provou-se o contrário". Não confirmada quer dizer que o critério não foi atingido, mas uma parte se sustenta. É a convenção desta apresentação; no placar, 6 refutadas e 2 não confirmadas, a H2 e a H3.

*Onde aparece: cena 6. Fonte: cap. 6, seção 6.2 e cap. 4, seção 4.5 (vereditos); a definição geral é inferência do banco. Marca: dissertação [A85].*

Exemplo do trabalho: A H2 é o caso de não confirmada como conjunção: a cláusula de CRPS vale em 16 de 20 e a de cobertura em 10 de 20 (N56; banco A6, N-A6-05; cap. 6, seção 6.4). H-C2, H-C3 e H-C4 são refutadas pelos critérios registrados em 22/10 (sem maioria significativa; ρ ≥ 0), e nenhum teste rejeita na direção oposta (A85; cap. 4, seção 4.5).

## 4. Foundation models

### foundation model tabular

É um modelo pré-treinado que prevê num dataset novo sem ser treinado nele, por aprendizado em contexto. No meu trabalho são o TabPFN e o TabFM.

*Onde aparece: cena 0. Fonte: cap. 2, seção 2.2; glossário da dissertação. Marca: dissertação.*

### TabPFN e TabFM

O TabPFN, versão 2.5, da Prior Labs, é do núcleo, é o professor da destilação e devolve uma distribuição na regressão. O TabFM, versão 1.0.1, do Google Research, é da extensão, é o líder de rank e devolve um número só.

*Onde aparece: cena 1. Fonte: cap. 3, seção 3.3; cap. 2, seção 2.2. Marca: dissertação [G-C7].*

### aprendizado em contexto (ICL)

Aprendizado em contexto, in-context learning ou ICL: o modelo recebe a tabela rotulada e a linha nova numa única entrada e prevê numa passagem, com os pesos congelados.

*Onde aparece: cena 5. Fonte: cap. 2, seção 2.2; glossário da dissertação. Marca: dissertação [A32].*

### zero-shot

É usar o modelo sem nenhum ajuste por dataset. Não é puro: o classificador padrão do TabPFN foi afinado em 43 tabelas reais.

*Onde aparece: cena 3. Fonte: cap. 3, seções 3.3 e 3.9. Marca: dissertação [A38, A39].*

### contexto

São as linhas rotuladas de treino que o modelo recebe na hora de prever. O teto é de 50 mil linhas; acima disso o modelo vê uma subamostra, o que não o exclui.

*Onde aparece: cena 5. Fonte: cap. 3, seção 3.3; cap. 5, seção 5.5; glossário da dissertação. Marca: dissertação [A36].*

### PFN

É a rede ajustada a um prior, prior-data fitted network: uma rede treinada em tabelas sintéticas para prever rótulos escondidos. Ela aproxima a preditiva posterior daquele prior.

*Onde aparece: cena 5. Fonte: cap. 2, seção 2.2. Marca: dissertação [A33].*

Exemplo do trabalho: Um intervalo que sai dessa preditiva só cobre o que anuncia se o prior servir ao dataset em mãos; isto é contexto da literatura (banco A6, A98; cap. 2, seção 2.2).

### prior e posterior

Prior é a crença antes dos dados: nos foundation models, são os mecanismos geradores das tabelas sintéticas; no teste bayesiano, é a pseudo-observação em zero. Posterior é a crença depois de ver os dados.

*Onde aparece: cena 3. Fonte: cap. 2, seções 2.2 e 2.5. Marca: dissertação [A20, A33].*

### modelo causal estrutural

É o prior do TabPFN: cada tabela sintética sai de um mecanismo em que variáveis causam outras. Que isso sirva a tabelas reais é hipótese dos autores, que eu não avaliei.

*Onde aparece: cena 5. Fonte: cap. 2, seção 2.2. Marca: dissertação [A34].*

### ensemble de inferência

É rodar o foundation model várias vezes sobre versões perturbadas da tabela e tirar a média. Usei 8 membros, que é o padrão do TabPFN, e espelhei isso no TabFM, cujo padrão é 32. Acima de 50 mil linhas de treino, o TabPFN tira a média de 4 subamostras com 8 membros cada.

*Onde aparece: cena 5. Fonte: cap. 3, seção 3.3. Marca: dissertação [A37].*

Exemplo do trabalho: Formulação exata, se perguntarem: 8 membros por modelo; acima de 50 mil linhas de treino, 4 subamostras de 50 mil, cada uma com 8 membros, 32 passagens, em 6 datasets (N22; banco A2, N-A2-05; cap. 3, seção 3.3).

### checkpoint e priors cientes de benchmark

Checkpoint são os pesos distribuídos. O classificador do TabPFN foi afinado em 43 tabelas reais, e o checkpoint só sintético muda a AUC entre menos 0,0051 e mais 0,0002. Já o ajuste difuso aos benchmarks públicos não se mede.

*Onde aparece: cena 5. Fonte: cap. 3, seção 3.9; cap. 7 (limitações). Marca: dissertação [A38, A88].*

## 5. Custo e decisão

### multicritério

Quer dizer que cada modelo recebe mais de uma nota: o acerto e três custos, que são treino, ajuste de hiperparâmetros e latência, todos medidos nas mesmas condições.

*Onde aparece: cena 0. Fonte: cap. 1, seção 1.4; cap. 3, seção 3.8. Marca: dissertação [G21].*

### latência de serviço

É o tempo amortizado para prever uma linha, em microssegundos: o hold-out inteiro em lote, dividido pelo número de linhas. Cada modelo roda no seu dispositivo natural: GBDT em CPU, os demais em GPU.

*Onde aparece: cena 1. Fonte: cap. 3, seção 3.8; glossário da dissertação. Marca: dissertação [A47, A48].*

### fronteira de Pareto

São os modelos que nenhum outro domina em qualidade e custo ao mesmo tempo. A composição da fronteira muda com o resumo de acurácia usado.

*Onde aparece: cena 7. Fonte: cap. 2, seção 2.6; cap. 4, seção 4.2; glossário da dissertação. Marca: dissertação [A50].*

### N realista e "a priori"

N realista é o número de datasets de um benchmark de verdade, aqui 18. A priori é a condição que se confere antes de treinar.

*Onde aparece: cena 1. Fonte: cap. 1, seção 1.3. Marca: dissertação [G18].*

### meta-característica e roteador

Meta-característica é uma propriedade do dataset medida antes de treinar: linhas, atributos, desbalanceamento, categóricas, tarefa. O roteador é um classificador pequeno que recebe essas propriedades e tenta prever a família vencedora.

*Onde aparece: cena 1. Fonte: cap. 5, seção 5.2; glossário da dissertação. Marca: dissertação [A53, G29].*

Exemplo do trabalho: No estudo de 11 modelos o roteador acertou 0,11 contra 0,44 da classe majoritária; no de 14, 0,72 contra 0,78 (banco A6, A102; cap. 5, seção 5.2).

### LODO

É deixar um dataset de fora, leave-one-dataset-out: o roteador treina em 17 datasets e é testado no que sobrou, e isso se repete 18 vezes.

*Onde aparece: cena 1. Fonte: cap. 5, seção 5.2; glossário da dissertação. Marca: dissertação [G31].*

Exemplo do trabalho: A conclusão que tiro é não aprendível sob LODO, com estas classes de roteador, neste N, e não uma impossibilidade geral (banco A6, A102; cap. 5, seção 5.2).

### linha de base da maioria

É responder sempre a família que mais vence. Ela acerta 0,44 no núcleo, 8 de 18, e 0,78 na grade de 14, 14 de 18; sem o helena, onde nenhum FM roda, 0,82 contra 0,76 da árvore.

*Onde aparece: cena 8. Fonte: cap. 5, seção 5.2. Marca: dissertação [A54].*

### regret normalizado

É a perda em relação ao melhor modelo do dataset, numa escala de zero a um: zero quando a família recomendada contém o melhor, um quando o melhor dela é o pior.

*Onde aparece: cena 1. Fonte: cap. 2, seção 2.6; cap. 5, seção 5.3; glossário da dissertação. Marca: dissertação [A52].*

### oráculo

É uma escolha feita com informação que não se tem na prática, como o resultado no próprio teste. Serve de teto, não de política.

*Onde aparece: cena 8. Fonte: cap. 5, seção 5.3; glossário da dissertação. Marca: dissertação [A56, A73].*

### política fixa e política executável

Política fixa é a regra que não aprende nada, como "sempre GBDT". Política executável é um único modelo escolhido antes. "Sempre TabFM" tem regret médio de 0,080 e pior caso de 1,000.

*Onde aparece: cena 8. Fonte: cap. 5, seção 5.3. Marca: dissertação [A55, A56].*

### matriz de decisão

São os 14 modelos em 6 critérios, com estrelas por terços. A interpretabilidade ali é um juízo qualitativo por família, não uma medida.

*Onde aparece: cena 8. Fonte: cap. 5, seção 5.1. Marca: dissertação [A58].*

### fluxograma de restrições

É uma cascata de quatro perguntas respondidas antes de treinar, sobre latência, mais de 10 classes e explicações auditáveis. É uma síntese dos estudos; não foi avaliado como política.

*Onde aparece: cena 8. Fonte: cap. 5, seção 5.5. Marca: dissertação [G30, A59].*

## 6. Destilação e incerteza

### nitidez

É a largura média dos intervalos previstos. Lê-se junto com a cobertura, porque um intervalo enorme sempre cobre, mas não informa nada.

*Onde aparece: cena 9 (reserva c9-r-cobertura). Fonte: cap. 2, seção 2.4. Marca: dissertação [F04].*

### destilação

É treinar um aluno barato para imitar as saídas de um professor caro. A pontual usa as médias do professor, e não se transfere; a distribucional usa as curvas de quantis, e se transfere em 16 de 20 datasets.

*Onde aparece: cena 0. Fonte: cap. 2, seção 2.3; cap. 6, seções 6.3 e 6.4; glossário da dissertação. Marca: dissertação [G32].*

Exemplo do trabalho: Na pontual, o aluno vence o controle em só 4 de 20; na distribucional, a retenção mediana é de 12 a 19% (banco A6, A101; cap. 6, seções 6.3 e 6.4).

### professor, aluno e controle

O professor é o TabPFN versão 2.5. O aluno é um XGBoost de 19 saídas treinado nas curvas do professor, e o controle é o mesmo XGBoost treinado por pinball nos rótulos reais.

*Onde aparece: cena 1. Fonte: cap. 6, seção 6.1; glossário da dissertação. Marca: dissertação [G33].*

Exemplo do trabalho: Não há temperatura nem mistura de rótulos no braço distribucional: o aluno vê só as curvas do professor, e o controle só os rótulos reais (N47; banco A6, N-A6-09; cap. 6, seção 6.1).

### quantil

É o valor abaixo do qual fica uma fração tau da distribuição prevista. Usei 19 níveis, de 0,05 a 0,95, fixados no pré-registro.

*Onde aparece: cena 9. Fonte: cap. 2, seção 2.4; cap. 6, seção 6.1. Marca: dissertação [A62].*

### perda pinball

É uma perda assimétrica que ensina um quantil: no nível 0,9, errar para baixo custa 0,9 por unidade e errar para cima custa 0,1.

*Onde aparece: cena 9. Fonte: cap. 2, seção 2.4; glossário da dissertação. Marca: dissertação [A100].*

Exemplo do trabalho: Num exemplo inventado, com valor real 100: prever 90 custa 0,9 vezes 10, que dá 9, e prever 110 custa 0,1 vezes 10, que dá 1 (banco A6, A100; ilustração).

### CRPS

Continuous ranked probability score: é a nota de uma distribuição prevista inteira, na unidade do alvo, e menor é melhor. Estimo como duas vezes a pinball média nos 19 níveis.

*Onde aparece: cena 9. Fonte: cap. 2, seção 2.4; glossário da dissertação. Marca: dissertação [A82].*

Exemplo do trabalho: No california de alvo binarizado, o aluno tem CRPS de 0,109 contra 0,180 do controle e, mesmo assim, cobre 59% contra 88%: nota global e cobertura são coisas diferentes (N49; banco A6, N-A6-06; recalculado dos artefatos).

### regra de pontuação própria

É uma nota em que não se ganha mentindo: a melhor nota esperada vem de reportar a distribuição em que se acredita. Log-loss e CRPS são próprias; cobertura sozinha não é.

*Onde aparece: cena 9 (fora da tela). Fonte: cap. 2, seções 2.1 e 2.4. Marca: dissertação [A83].*

### cobertura (PICP)

Prediction interval coverage probability: é a fração dos valores observados que caem dentro do intervalo previsto. O nominal de 80% vai do quantil 0,10 ao 0,90, e mais ou menos 5 pontos percentuais quer dizer cobrir entre 75 e 85%.

*Onde aparece: cena 9. Fonte: cap. 2, seção 2.4; glossário da dissertação. Marca: dissertação [A71].*

Exemplo do trabalho: O aluno destilado puro fica nessa faixa em 10 de 20 datasets, 2 dos 5 centrais (banco A6, A98; cap. 6, seção 6.4).

### curva de confiabilidade

Para cada nível tau, é a fração de casos em que o alvo ficou abaixo do quantil previsto. O que decide a cobertura é a inclinação da curva entre dois níveis, não a posição dela.

*Onde aparece: cena 9. Fonte: cap. 2, seção 2.4; cap. 6, seção 6.6. Marca: dissertação [A98].*

Exemplo do trabalho: No professor, em fps_benchmark, no nível nominal 0,20, só 8,2% dos alvos ficam abaixo do quantil, contra os 20% esperados: caudas largas demais e centro quase perfeito, uma forma em S (banco A6, A98; cap. 2, seção 2.4).

### incerteza aleatória e epistêmica

Aleatória é a incerteza do próprio fenômeno, o ruído que nenhum modelo remove; epistêmica é a dúvida do modelo por falta de dados ou de conhecimento, e diminui com mais dados. A dissertação não usa essa classificação: o que o TabPFN devolve é uma aproximação da distribuição preditiva posterior, que mistura as duas, e os 19 quantis não as separam. O que eu medi foi se a incerteza está calibrada.

*Onde aparece: cena 9 (pergunta A81, em c9-curva). Fonte: cap. 2, seções 2.2 e 2.4 (preditiva posterior); a classificação é contexto da literatura, sem referência nomeada. Marca: contexto [A81].*

### rotulagem OOF

Fora da dobra, out-of-fold: cada dobra do pool é rotulada por um professor que teve só as outras dobras como contexto. Isso protege a calibração, não o desempenho preditivo.

*Onde aparece: cena 1. Fonte: cap. 6, seção 6.6; glossário da dissertação. Marca: dissertação [A65].*

### retenção

É a fração da vantagem de CRPS do professor sobre o controle que o aluno preserva. Como é uma divisão, fica instável quando essa vantagem é pequena.

*Onde aparece: cena 9. Fonte: cap. 6, seção 6.4; glossário da dissertação. Marca: dissertação [A66].*

Exemplo do trabalho: No meu resultado, a retenção mediana fica entre 12 e 19% (banco A6, A101; cap. 6, seção 6.4).

### cruzamento de quantis

É quando o quantil de nível menor sai acima do de nível maior. Ordenar os 19 valores de cada linha corrige.

*Onde aparece: cena 9. Fonte: cap. 6; glossário da dissertação. Marca: dissertação [A72].*

Exemplo do trabalho: Os cruzamentos afetam uma mediana de 96% das linhas do hold-out, e a reordenação melhora ou empata o CRPS em 20 de 20 datasets nos dois braços (banco A6, A100; cap. 6, seção 6.6).

### QRF e NGBoost

São as linhas de base sem professor. O QRF, floresta de regressão quantílica, lê os quantis dos alvos guardados em cada folha; o NGBoost faz boosting de gradiente natural dos parâmetros de uma distribuição.

*Onde aparece: cena 9. Fonte: cap. 2, seção 2.4; cap. 6, seção 6.7. Marca: dissertação [A73].*

Exemplo do trabalho: O aluno vence o melhor dos dois, em configuração padrão, em 17 de 20 datasets em CRPS, e perde para o QRF em 3 de 20 (banco A6, A100; cap. 6, seções 6.7 e 6.9).

### E1, E2 e E3

E1 é o aluno contra QRF e NGBoost. E2 é o regret que pondera acurácia, com peso w, e latência, calculado sobre ranks. E3 é o custo de decisão quando faltar custa 9 vezes mais que sobrar.

*Onde aparece: cena 1. Fonte: cap. 6, seções 6.7 e 6.8; cap. 5, seção 5.4. Marca: dissertação [A57, A73, A76].*

### H1, H2 e H3

São as hipóteses registradas em 15 de julho de 2026. H1 diz que o ponto retém metade da vantagem; H2, que a distribuição vence em CRPS com cobertura de 80% e de 90% a mais ou menos 5 pontos percentuais; H3, que o aluno domina numa faixa de latência.

*Onde aparece: cena 9. Fonte: cap. 6, seção 6.2. Marca: dissertação [A61].*

### H-C1 a H-C4

São as hipóteses registradas antes da análise por instância. A de alta concordância foi confirmada; as de ganho onde o XGBoost está inseguro, de ganho na classe minoritária e de ganho que encolhe com o tamanho foram refutadas pelos critérios registrados.

*Onde aparece: cena 6. Fonte: cap. 4, seção 4.5. Marca: dissertação [A44].*

### fronteira de serviço

É a comparação, na mesma régua de CRPS e latência, de três formas de baratear o professor: destilar, reduzir o contexto e encolher o ensemble.

*Onde aparece: cena 1. Fonte: cap. 6, seção 6.5. Marca: dissertação [G32, A75].*

Exemplo do trabalho: A quantização da atenção não foi medida e fica como quarto braço no trabalho futuro (banco A6, A101; cap. 7, seção 7.5).

### portão de vantagem e regra de decisão

A regra de decisão são três checagens antes de destilar: o portão, o QRF padrão e o professor com ensemble menor. O portão pede um professor claramente melhor que o controle; o corte de 13,6% é a mediana destes 20 datasets, na versão oráculo.

*Onde aparece: cena 1. Fonte: cap. 6, seção 6.9. Marca: dissertação [G32, A73, A75, A77].*

### ablação

É repetir o experimento sem uma peça para ver o que ela faz. Na ablação OOF, tiro a proteção contra vazamento na rotulagem.

*Onde aparece: cena 1. Fonte: cap. 6, seção 6.6. Marca: dissertação [G32].*

## 7. Campos vizinhos

### predição conformal

É um ajuste por fora do modelo: num conjunto de calibração reservado, mede-se o erro e corrige-se a largura dos intervalos. Garante cobertura na média, não linha a linha. Isto é contexto da literatura, não resultado meu.

*Onde aparece: cena 9. Fonte: cap. 2, seção 2.4; contexto: Vovk et al. (2005); Lei et al. (2018). Marca: contexto [A97].*

Exemplo do trabalho: No meu trabalho entra como um passo de calibração no estilo conformal, em piloto de 5 datasets: cobertura mais perto do nominal em 5 de 5 no aluno e em 3 de 5 no controle, sem a garantia formal do método padrão (banco A6, A98 e N-A6-01; cap. 6, seção 6.6).

### permutabilidade

É a única suposição da predição conformal: as linhas de calibração e as futuras vêm do mesmo processo, e a ordem não importa. Isto é contexto da literatura, não resultado meu.

*Onde aparece: cena 9 (fora da tela). Fonte: cap. 2, seção 2.4; contexto: Vovk et al. (2005). Marca: contexto [A97, N-A6-02].*

Exemplo do trabalho: No piloto, ela é mais fraca no braço do aluno, porque os rótulos do professor foram gerados com o pool inteiro (N59; banco A6, N-A6-02; relatório estendido).

### CQR

É a regressão quantílica conformalizada, conformalized quantile regression: corrige os dois quantis previstos por um escore, o maior entre o quantil inferior menos y e y menos o quantil superior. O piloto usou uma variante por nível, no estilo CQR. Isto é contexto da literatura, não resultado meu.

*Onde aparece: cena 9 (fora da tela). Fonte: cap. 2, seção 2.4; contexto: Romano et al. (2019). Marca: contexto [A97, N-A6-01].*

Exemplo do trabalho: A variante do piloto desloca cada um dos 19 quantis pelo quantil empírico dos resíduos na calibração, sem o termo n mais um (N58; banco A6, N-A6-01; relatório estendido e código do piloto).

### cobertura marginal e condicional

Cobertura marginal vale na média de todas as linhas. Cobertura condicional valeria para cada linha ou subgrupo. A garantia conformal é só marginal. Isto é contexto da literatura, não resultado meu.

*Onde aparece: cena 9 (fora da tela). Fonte: cap. 2, seção 2.4; contexto: Barber et al. (2021). Marca: contexto [A97].*

### conformal como complemento e competidor

Como complemento, o passo conformal é aplicado sobre o aluno e corrige a cobertura, o que testei em piloto de 5 datasets. Como competidor, é aplicado sobre o professor e dá garantia sem aluno, pagando a latência do professor.

*Onde aparece: cena 15. Fonte: cap. 7 (trabalho futuro); cap. 2, seção 2.7; contexto: Park et al. (2026). Marca: dissertação [A95].*

Exemplo do trabalho: A rota do professor eu não medi; ela é de Park e colegas, de 2026, e fica como trabalho futuro (banco A6, N-A6-07; cap. 7, seção 7.5).

### calibração de probabilidades e ECE

Um modelo é calibrado quando, entre os casos em que ele diz 70%, cerca de 70% são positivos. O ECE, erro de calibração esperado, resume o desvio num número. Em classificação, a dissertação não mediu isso. Isto é contexto da literatura, não resultado meu.

*Onde aparece: cena 3. Fonte: contexto: Guo et al. (2017); Naeini et al. (2015). Marca: contexto [A99].*

### rótulos suaves

São as probabilidades que o professor dá também às classes erradas, e que carregam informação que o rótulo verdadeiro não tem. Na regressão, o análogo é a curva de quantis. Isto é contexto da literatura, não resultado meu.

*Onde aparece: cena 9 (fora da tela). Fonte: cap. 2, seção 2.3; contexto: Hinton et al. (2015). Marca: contexto [A101].*

### seleção de algoritmos

É o problema formulado por Rice em 1976: prever o melhor algoritmo para um problema a partir de características medidas antes de rodar.

*Onde aparece: cena 1. Fonte: cap. 2, seções 2.6 e 2.7. Marca: dissertação [A102].*

### TACO, CRUMB, MotherNet e FP8

São formas de acelerar foundation models: TACO e CRUMB encolhem o contexto, a MotherNet gera uma rede pequena de uma vez, e o FP8 faz a atenção com números de 8 bits. Eu cito esses trabalhos; não os rodei.

*Onde aparece: cena 1. Fonte: cap. 2, seção 2.7. Marca: dissertação [G36].*

### Pocket FM

É o trabalho de maio de 2026 que estabeleceu a destilação de foundation models tabulares, em classificação. A dissertação herda dele a rotulagem OOF.

*Onde aparece: cena 1. Fonte: cap. 2, seção 2.7. Marca: dissertação [G36, A84].*

### Jeong et al. (2026)

É o trabalho de outubro de 2026 que destila, em regressão, só o alvo pontual, com outra receita e professores mais novos. A reconciliação com o meu resultado negativo pontual é proposta, não demonstrada.

*Onde aparece: cena 1. Fonte: cap. 2, seção 2.7; cap. 6, seção 6.3. Marca: dissertação [A80].*

### "isolados" e erosão parcial

Isolados quer dizer que cada método se compara só com o modelo cheio, nunca com os outros. Erosão parcial quer dizer que duas lacunas foram em parte ocupadas por outros trabalhos, de Poeta e colegas e de Jeong e colegas, e foram redelimitadas.

*Onde aparece: cena 1. Fonte: cap. 2, seções 2.7 e 2.8. Marca: dissertação [G36].*

## 8. Conduta e registro

### pré-registro

É escrever e datar a hipótese e o critério de decisão antes de rodar o experimento, para que o critério não seja escolhido depois do resultado.

*Onde aparece: cena 1. Fonte: cap. 3, seção 3.1; cap. 6, seção 6.2. Marca: dissertação [G-I5].*

### análise registrada

É um degrau abaixo do pré-registro: o desenho foi escrito antes de ler o resultado, mas sem carimbo de tempo independente. É o caso do E2.

*Onde aparece: cena 8. Fonte: cap. 5, seção 5.4. Marca: dissertação [G-I5, A57].*

### errata pública

É a correção de um erro feita em registro novo, com o histórico preservado. São duas: o dataset chamado "diamonds" era o kin8nm, corrigido em 20 de julho de 2026, e o "superconduct" era o online_news, corrigido em 19 de outubro de 2026.

*Onde aparece: cena 1. Fonte: cap. 3, seção 3.2 (notas de identidade); `docs/errata-*.md`. Marca: dissertação [A89].*

### relatório técnico

É um texto público sem revisão por pares. Vale para os dois relatórios derivados deste trabalho e para o relatório do TabFM.

*Onde aparece: cena 1. Fonte: cap. 1, seção 1.5. Marca: dissertação [G-I5].*

### verificações datadas

São buscas de literatura feitas em datas registradas, de julho a 23 de novembro de 2026. Toda frase do tipo "nenhum trabalho faz X" vale até a última busca.

*Onde aparece: cena 1. Fonte: cap. 2, seções 2.7 e 2.8. Marca: dissertação [A84].*

### piloto

É um experimento pequeno e declarado como tal, que não confirma hipótese. O exemplo é o passo conformal em 5 datasets.

*Onde aparece: cena 9. Fonte: cap. 6, seção 6.6. Marca: dissertação [N-A6-05].*

Exemplo do trabalho: É por isso que a H2 continua não confirmada, mesmo com o reparo: um piloto de 5 não confirma uma hipótese registrada em 20 (N56; banco A6, N-A6-05; cap. 6, seção 6.6).

### licença não comercial

Os pesos do TabPFN 2.5 e do TabFM só permitem pesquisa e avaliação, e a do TabPFN proíbe usar as saídas para destilar um modelo competitivo com ele; quem qualifica "competitivo" é o licenciante. O aluno é resultado de pesquisa; levá-lo à produção exige rever esses termos.

*Onde aparece: cena 5. Fonte: cap. 7, seção 7.4; cap. 5, seção 5.5. Marca: dissertação [A90].*

## Termos que faltam

Listados sem definição, como pedido. Os três primeiros já constam como excluídos no fim de `GLOSSARIO-UNICO.md`, por dependerem de referência não conferida; os demais apareceram ao escrever o bloco de campos vizinhos. Incerteza aleatória e epistêmica, escore de Brier e intervalo de credibilidade ganharam verbete, sem referência nomeada.

- rearranjo monótono (excluído no glossário único: referência de memória)
- escalonamento de temperatura, escalonamento de Platt e regressão isotônica (excluídos no glossário único; tratados no bloco de campos vizinhos só com Guo et al., 2017)
- os quatro espaços de Rice (excluído no glossário único: fonte secundária)
- nitidez (largura média do intervalo), usada junto com a cobertura
- diagrama de confiabilidade em classificação
- escore de não conformidade e conjunto de calibração
- garantia em amostra finita
- quantização e poda
- meta-aprendizado
- preditiva posterior
- temperatura (na destilação de Hinton et al., 2015)
- pseudo-replicação (dobras tratadas como réplicas)

---

# Se a banca perguntar sobre campos vizinhos

> Bloco de apoio do roteiro falado. Não segue o formato por parada: é para estudar e para responder quando a conversa sair do meu trabalho e entrar na área ao lado.
> Fonte única: `banco/A6-campos-vizinhos.md` (A97 a A103, G37 e as perguntas novas N47, N48, N49, N56, N58, N59, N60 e N61).
> Regra de leitura: tudo o que está em "O que é" é contexto da literatura, não resultado meu, e leva a referência. "Como encosta no meu trabalho" é o que a dissertação mediu, com âncora na numeração do PDF da versão curta. "Relatório estendido" é a versão longa. "Conta minha sobre o artefato" é número recalculado dos arquivos de resultado que não está escrito no texto da dissertação.

## Abertura

O meu trabalho encosta em cinco campos vizinhos, e usa um sexto como ferramenta de medição. Os cinco são a predição conformal, a calibração, a regressão distribucional, a destilação e a seleção de algoritmos; o sexto é a comparação estatística de classificadores. Em nenhum deles eu proponho método novo: uso as ideias como ferramenta, e em cada um digo o que medi e o que deixei de fora. Começo pela predição conformal, que é o vizinho mais próximo da minha destilação.

## 1. Predição conformal

### O que é

Isto é contexto da literatura, não resultado meu (Vovk, Gammerman e Shafer, 2005; Romano, Patterson e Candès, 2019). O problema: um modelo promete um intervalo de 80% e, em dados novos, cobre 60%. A predição conformal conserta isso por fora, sem mexer no modelo. Eu separo um conjunto de calibração, meço ali o quanto o modelo erra e ajusto os intervalos pelo quantil desses erros. Num exemplo inventado, com dez erros em ordem crescente e meta de 80%, pego o nono erro, e não o oitavo, porque a linha nova pode cair em qualquer das onze posições. A afirmação precisa: a cobertura média fica em pelo menos um menos alfa, em amostra finita, supondo só que os dados sejam permutáveis.

### Como encosta no meu trabalho

O aluno destilado puro, sem nenhum reparo, fica dentro de mais ou menos 5 pontos percentuais da cobertura nominal de 80% em só 10 de 20 datasets (2 de 5 centrais). Por isso a H2 não se confirma como conjunção: a cláusula de CRPS vale em 16 de 20 e a de cobertura não. *Âncora: cap. 6, seções 6.2 e 6.4.*

O que eu fiz com a ideia conformal foi um passo de calibração no estilo conformal, num piloto de 5 datasets, declarado como piloto: 3 sementes, 10% do pool reservado para calibração, uma correção por nível de quantil nos dois braços. A cobertura ficou mais perto do nominal em 5 de 5 datasets no aluno e em 3 de 5 no controle, e o CRPS ficou essencialmente inalterado (a maior variação entre os 10 braços é de 0,93%). A ordem entre aluno e controle em CRPS não mudou em nenhum dos 5. A dissertação resume: destilar e conformalizar são complementares. *Âncora: cap. 2, seção 2.4; cap. 6, seção 6.6; relatório estendido, apêndice C; `results/distillation/pilot_conformal.csv`.*

O que eu não medi: a combinação do aluno com o passo conformal nos 20 datasets; um QRF ou um NGBoost conformalizados; a rota conformal aplicada direto no professor; curvas de confiabilidade nível a nível depois do passo conformal. E a correção que usei é por nível, sem o termo n mais um, então eu não atribuo ao piloto a garantia formal do método padrão. Na tese ela fica como trabalho futuro. *Âncora: cap. 7, seção 7.5.*

### Se perguntarem

- **(G37)** A predição conformal parece ligada ao trabalho. O que a dissertação diz dela? **R:** Diz pouco, e em três lugares. Na fundamentação, define o passo conformal em duas frases e cita Vovk e Romano. No capítulo de destilação, usa a ideia num piloto de 5 datasets para aproximar do nominal a cobertura do aluno, que sozinho cumpre só 10 de 20. E nos trabalhos relacionados e no trabalho futuro, cita a rota conformal aplicada ao próprio professor, de Park e colegas. *Âncora: cap. 2, seções 2.4 e 2.7; cap. 6, seção 6.6; cap. 7, seção 7.5.*
- **(A97)** Primeiro ponto: que problema a predição conformal resolve? **R:** Um intervalo previsto é uma promessa de frequência: "o valor cai aqui em 80% dos casos". Nada no treino obriga o modelo a cumprir essa promessa em dados novos. No meu trabalho isso acontece de fato: o aluno destilado puro fica perto do prometido em só 10 de 20 datasets. *Âncora: cap. 6, seção 6.4; contexto: Vovk, Gammerman e Shafer (2005).*
- **(A97)** Segundo ponto: como funciona a versão dividida, e de onde vem o "n mais um"? **R:** Isto é contexto da literatura. Divido os dados em treino e calibração, treino o modelo só no treino, e em cada linha de calibração calculo um escore de não conformidade, por exemplo o erro absoluto. Tomo o escore de posição "teto de n mais um vezes um menos alfa" e alargo a previsão por ele. Num exemplo inventado com 10 linhas e alfa de 0,2, a posição é a nona, o escore é 3,1, e a linha nova fica abaixo dele em 9 de 11 casos, cerca de 0,82; com a oitava posição seriam 8 de 11, cerca de 0,73, abaixo do prometido. A garantia é cobertura de pelo menos um menos alfa em amostra finita, para qualquer modelo e qualquer distribuição, desde que calibração e linha nova sejam permutáveis; sem empates nos escores, ela também não passa de um menos alfa mais um sobre n mais um. *Âncora: contexto: Vovk, Gammerman e Shafer (2005), na bibliografia da dissertação; Lei et al. (2018), fora da bibliografia.*
- **(A97)** Terceiro ponto: o que é a regressão quantílica conformalizada, o CQR? **R:** Isto é contexto da literatura. Em vez de uma largura fixa para todo mundo, parto de dois quantis previstos, um inferior e um superior, que já variam de linha para linha. O escore é o máximo entre "quantil inferior menos y" e "y menos quantil superior": positivo quando o alvo escapa do intervalo, negativo quando sobra folga. Num exemplo inventado, com intervalo previsto de 10 a 20 e alvos 22, 15 e 8, os escores são 2, menos 5 e 2; se o quantil corrigido for 2, todo intervalo novo alarga 2 de cada lado. A garantia é a mesma da versão dividida. *Âncora: contexto: Romano, Patterson e Candès (2019), Teorema 1, na bibliografia da dissertação.*
- **(A97)** Quarto ponto: a garantia vale para cada linha? **R:** Não. Isto é contexto da literatura: a garantia é marginal, uma média sobre todas as linhas. Um método pode cobrir 95% dos casos fáceis e 50% dos difíceis e ainda cumprir 80% no total. Cobertura condicional exata, sem suposição sobre a distribuição, é impossível com intervalos de comprimento finito; o CQR melhora a adaptação por linha, mas a garantia formal continua marginal. A dissertação não discute cobertura condicional. *Âncora: contexto: Barber, Candès, Ramdas e Tibshirani (2021), fora da bibliografia.*
- **(A97)** Quinto ponto: o que a predição conformal não faz? **R:** Ela não deixa a distribuição mais nítida e não corrige a forma: ela desloca limites. Se os quantis estão no lugar errado de um jeito que depende da linha, o deslocamento acerta a frequência média e deixa o erro de forma. Por isso não há por que esperar, em geral, melhora do CRPS, que é a nota da distribuição inteira. No meu piloto o CRPS variou menos de 1% nos 10 braços. *Âncora: contexto: Romano, Patterson e Candès (2019); resultado: relatório estendido, apêndice C; `results/distillation/pilot_conformal.csv`.*
- **(A97)** Sexto ponto: quanto custa? **R:** Custa dados: as linhas de calibração não treinam o modelo. Com poucas linhas de calibração, a cobertura realizada oscila mais em torno do nominal. No meu piloto reservei 10% do pool. Existe a versão completa, que reaproveita os dados e é mais cara em computação; Lei e colegas a comparam com a dividida, e a dissertação não a discute. *Âncora: relatório estendido, apêndice C; contexto: Lei et al. (2018).*
- **(A98)** Se a predição conformal conserta a cobertura, por que não conformalizar o controle, ou um QRF, e dispensar o professor? **R:** Foi exatamente a pergunta que registrei antes do piloto. Nos 5 datasets, o passo conformal aproximou a cobertura do nominal nos dois braços e deixou o CRPS quase parado, e o aluno continuou à frente nos três datasets em que vencia: em cpu_activity, por exemplo, 1,177 contra 1,289 depois do passo conformal. Conformalizar ajusta a largura; destilar traz a forma, que veio do professor. O limite é claro: é um piloto de 5 datasets, a combinação não foi medida nos 20, e um QRF conformalizado não foi medido; onde o QRF padrão já vence o aluno, em 3 de 20, a regra manda ficar com ele. *Âncora: cap. 6, seções 6.6, 6.7 e 6.9; relatório estendido, apêndice C; `docs/desenho-melhorias-finais.md` (pré-registro do E4); valores por dataset recalculados de `results/distillation/pilot_conformal.csv`.*
- **(A98)** E o QRF conformalizado, o que se pode dizer sem ter medido? **R:** Só o que está medido e uma leitura minha, rotulada. Medido: sem reparo, o aluno vence o melhor entre QRF e NGBoost padrão em 17 de 20 em CRPS. Pelo relatório estendido, o QRF padrão também fica dentro da faixa de cobertura em só 8 de 20, então também precisaria de reparo. Minha leitura, que é inferência e não medição, é que, se o passo conformal se comportar no QRF como nos dois braços do piloto, o placar de CRPS não mudaria. *Âncora: cap. 6, seção 6.7; relatório estendido, cap. 7, seção 7.8 (QRF 8 de 20).*
- **(A98)** O professor é bayesiano. A cobertura dele não basta? **R:** Isto é contexto da literatura. O TabPFN aproxima uma distribuição preditiva sob o prior com que foi pré-treinado, e um intervalo bayesiano só tem a cobertura que anuncia se o prior servir ao dataset em mãos e se a rede aproximar bem a posterior; nada disso se verifica de antemão. A garantia conformal não depende disso: vale para qualquer modelo, sob permutabilidade. É o ponto de partida de Park e colegas, que aplicam o passo conformal ao próprio foundation model. *Âncora: cap. 2, seções 2.2 e 2.7; contexto: Vovk, Gammerman e Shafer (2005); Park, Park e Chang (2026).*
- **(A95)** O que quer dizer "conformal como complemento e competidor"? **R:** Complemento: aplicado sobre o aluno, aproximou do nominal, num piloto de 5 datasets, a cobertura que a destilação não entrega, e custa uma soma por quantil, sobre um aluno que serve a cerca de cem microssegundos por linha. Competidor: aplicado sobre o próprio professor, como fazem Park e colegas em setembro de 2026, dá garantia de cobertura sem aluno nenhum, mas a cada previsão se paga a latência do foundation model. Eu não medi a rota do professor; fica como trabalho futuro. *Âncora: cap. 2, seção 2.7; cap. 7, seção 7.5; relatório estendido, cap. 8 (o título "complemento e competidor"); contexto: Park, Park e Chang (2026).*
- **(N56)** Se o passo conformal conserta a cobertura, por que a H2 não é dada como confirmada? **R:** Porque a hipótese registrada era sobre o aluno destilado puro, e eu não mudo a hipótese depois de ver o resultado. A H2 pedia duas coisas juntas: CRPS melhor que o controle, que vale em 16 de 20, e cobertura dentro de mais ou menos 5 pontos, que vale em 10 de 20. O passo conformal foi um reparo testado depois, num piloto de 5 datasets, e um piloto não confirma uma hipótese registrada em 20. O veredito fica: H2 não confirmada como conjunção, com um reparo promissor medido em pequena escala. *Âncora: cap. 6, seções 6.2, 6.4 e 6.6.*
- **(N58)** O piloto usou o CQR de Romano, com a garantia formal? **R:** Não exatamente; foi um passo de calibração no estilo conformal. O CQR original usa o escore bilateral e o quantil com a correção n mais um. O meu piloto fez uma correção por nível: para cada um dos 19 quantis, desloquei o quantil previsto pelo quantil empírico dos resíduos na calibração, sem o termo n mais um. Com centenas a milhares de linhas de calibração a diferença numérica é desprezível, mas a garantia formal que eu cito é a do método padrão, e não a atribuo ao piloto; a dissertação diz o mesmo. *Âncora: cap. 2, seção 2.4; relatório estendido, apêndice C ("estilo CQR"); `scripts/pilot_conformal.py`; contexto: Romano, Patterson e Candès (2019).*
- **(N59)** A suposição de permutabilidade vale no piloto? **R:** No controle, sim: calibração e teste são sorteios dos mesmos dados. No aluno há uma ressalva, que declarei antes de rodar: os rótulos do professor foram gerados fora da dobra sobre o pool inteiro, então as linhas que viraram calibração participaram, pelo contexto do professor, dos alvos de treino do aluno. É uma quebra fraca, só no braço destilado; estender aos 20 exigiria regenerar esses rótulos só dentro dos 90% de treino. A ressalva está na versão curta e no relatório estendido. *Âncora: cap. 6, seção 6.6; relatório estendido, apêndice C; `docs/desenho-melhorias-finais.md`.*
- **(N60)** Por que o passo conformal piorou a cobertura do controle em california? **R:** Porque ali o controle já sobrecobria: prometia 80% e cobria 88%. Depois do passo conformal foi para quase 90%, e a distância ao nominal subiu de 8,06 para 9,63 pontos percentuais. A outra exceção, cps88wages, já estava a 0,21 ponto do nominal e foi para 0,57. Minha leitura para california, que é inferência e não medição, é que o alvo ali é binarizado: com alvo de dois valores os resíduos têm muitos empates, e a garantia vira só o piso, sem teto. *Âncora: relatório estendido, apêndice C; recalculado de `results/distillation/pilot_conformal.csv`.*
- **(N61)** O passo conformal foi verificado nos 19 níveis ou só no intervalo central? **R:** O ajuste é feito nos 19 níveis, um deslocamento por quantil. O que o piloto registrou foram o CRPS, que usa os 19 níveis, e a cobertura dos intervalos de 80 e de 90%; nas duas coberturas o placar é o mesmo, 5 de 5 no aluno e 3 de 5 no controle, pela minha conta sobre o artefato no caso do de 90%. Curvas de confiabilidade nível a nível depois do passo conformal, eu não gerei. Então afirmo que os intervalos centrais se aproximaram do nominal e que a nota global não piorou, e não que cada nível ficou calibrado. *Âncora: `results/distillation/pilot_conformal.csv` (colunas crps, picp80, picp90).*

### Cuidado

- Não diga "o passo conformal garante a cobertura no meu trabalho". Diga "um passo de calibração no estilo conformal, em piloto de 5 datasets, aproximou a cobertura do nominal; a garantia formal é a do método padrão".
- Não diga "conserta a cobertura dos dois braços". Diga "5 de 5 no aluno e 3 de 5 no controle; em california o controle se afastou do nominal".
- Não diga "destilado e conformalizado resolve a H2". Diga "a combinação não foi medida nos 20".
- Não diga "a garantia vale para cada cliente" ou "para cada linha". Diga "a garantia é marginal, na média".
- Não cite Papadopoulos como origem da versão dividida: o banco não conferiu essa atribuição.
- O termo: digo "predição conformal" para o campo e "passo conformal" para o reparo. Se a banca disser "conformal", é o mesmo.

## 2. Calibração

### O que é

Isto é contexto da literatura, não resultado meu (Guo, Pleiss, Sun e Weinberger, 2017; Naeini, Cooper e Hauskrecht, 2015). O problema: um classificador que diz "70% de chance" só é útil se, entre os casos em que ele diz 70%, cerca de 70% forem de fato positivos. Isso é calibração, e é diferente de ordenar bem. Num exemplo inventado, o modelo dá 0,9 a cem casos e só 60 são positivos: a ordenação pode estar ótima, e mesmo assim o 0,9 deveria ser 0,6. A afirmação precisa: o diagrama de confiabilidade compara confiança média e frequência observada por faixa, e o erro de calibração esperado, o ECE, é a média dessas distâncias, ponderada pelo tamanho de cada faixa.

### Como encosta no meu trabalho

Em classificação, eu não medi calibração. A métrica primária da binária é a ROC-AUC, que só olha a ordenação; na multiclasse é a log-loss, que é uma regra de pontuação própria e pune juntos o erro e a confiança mal calibrada, mas não separa os dois. Na binária a log-loss é reportada como métrica secundária, sem ordenar modelos. Não há ECE, diagrama de confiabilidade nem recalibração de classificadores na dissertação. É um limite que eu declaro. *Âncora: cap. 2, seção 2.1; cap. 3, seção 3.6; `src/evaluation/metrics.py`.*

Em regressão, sim: a calibração foi medida no capítulo de destilação, pela cobertura do intervalo de 80% e por curvas de confiabilidade por quantil. Nessas curvas o eixo horizontal não é uma probabilidade emitida pelo modelo; é o nível do quantil, fixado por quem avalia. *Âncora: cap. 2, seção 2.4; cap. 6, seção 6.6.*

### Se perguntarem

- **(A99)** A tese mediu se as probabilidades dos classificadores são calibradas? **R:** Não de forma dedicada; é um limite que eu declaro. Na binária a métrica primária é a AUC, que só olha a ordenação e ignora calibração. Na multiclasse é a log-loss, que pune a confiança mal calibrada junto com o erro, mas não separa as duas coisas. A calibração foi estudada a fundo só na regressão distribucional, no capítulo de destilação. *Âncora: cap. 2, seção 2.1; cap. 3, seção 3.6; cap. 6, seção 6.6.*
- **(A99, A09)** O empate binário é medido por AUC. Isso diz algo sobre a qualidade das probabilidades? **R:** Não. A AUC é a chance de um positivo sorteado receber nota maior que um negativo sorteado: só a ordenação conta. Num exemplo inventado, se eu multiplicar todas as probabilidades de um modelo por meio, a AUC não muda e a calibração fica péssima. Então o empate do benchmark é um empate de discriminação; qual família entrega probabilidades mais confiáveis, eu não medi. *Âncora: cap. 2, seção 2.1; cap. 3, seção 3.6.*
- **(A99)** Como se conserta a calibração de um classificador? **R:** Isto é contexto da literatura. Os reparos usam um conjunto reservado e uma transformação simples do escore: o escalonamento de Platt ajusta uma sigmoide; o escalonamento de temperatura divide os logits por uma constante e, por isso, não muda a classe prevista nem a acurácia; a regressão isotônica ajusta uma função monótona em degraus, mais flexível e mais faminta de dados. Nenhum deles traz a garantia de amostra finita da predição conformal. Eu não apliquei nenhum aos classificadores do benchmark. *Âncora: contexto: Guo, Pleiss, Sun e Weinberger (2017), que revisam os três métodos; fora da bibliografia da dissertação.*
- **(A99)** O ECE é uma boa medida? **R:** Isto é contexto da literatura. Ele é fácil de ler, mas depende de quantas faixas eu uso e não é uma regra de pontuação própria. Guo e colegas mostram redes modernas que melhoram o erro de classificação enquanto pioram a log-loss, e ligam isso à má calibração. Por isso a log-loss, que é própria, é a escolha mais segura como nota única, e foi a que usei na multiclasse. *Âncora: cap. 2, seção 2.1; contexto: Guo, Pleiss, Sun e Weinberger (2017); Naeini, Cooper e Hauskrecht (2015).*
- **(A98)** Na curva de confiabilidade, o que quer dizer "o que decide é a inclinação"? **R:** Para cada nível de quantil, marco no eixo horizontal o nível nominal e no vertical a fração de casos em que o alvo ficou abaixo do quantil previsto; calibrado é a diagonal. A cobertura do intervalo entre os quantis 0,10 e 0,90 é a altura da curva em 0,90 menos a altura em 0,10, e uma diferença depende de quanto a curva sobe, não de onde ela está. Num exemplo inventado, uma curva que passa por 0,15 em 0,10 e por 0,95 em 0,90 está inteira acima da diagonal e cobre exatamente 80%; outra que passa por 0,20 e 0,80 cruza a diagonal e cobre só 60%. Mais íngreme que a diagonal, intervalos largos demais; mais plana, estreitos demais. *Âncora: cap. 2, seção 2.4; cap. 6, seção 6.6.*
- **(A98)** Há um exemplo real de curva mal calibrada? **R:** Sim, o professor em fps_benchmark. A curva dele tem forma de S: no nível nominal 0,20, a fração de alvos abaixo do quantil é de 8,2%, contra os 20% esperados. Isso quer dizer caudas largas demais com o centro quase perfeito. *Âncora: cap. 2, seção 2.4 (figura dos quantis e da cobertura).*
- **(N48)** O próprio professor é bem calibrado? Se não é, o que o aluno herda? **R:** Em geral melhor que os alunos, mas não sempre. Pelo relatório estendido, o professor fica dentro de mais ou menos 5 pontos do nominal em 15 de 20 datasets e sobrecobre nos outros 5; o caso extremo é o california de alvo binarizado, 95% para um nominal de 80. O aluno não herda o defeito do mesmo jeito: tende ao contrário, a subcobrir, em 9 dos 10 datasets em que falha. Minha leitura, que é inferência, é que regredir nos quantis do professor por erro quadrático estreita os intervalos; a dissertação não testa esse mecanismo. *Âncora: cap. 2, seção 2.4 (fps_benchmark); relatório estendido, cap. 7, seção 7.5 (15 de 20, 0,951 no california, 9 dos 10).*

### Cuidado

- Não diga "a tese mostrou que os modelos são bem calibrados". Diga "em classificação, calibração não foi medida; em regressão, a cobertura do aluno fica fora da faixa em 10 de 20 datasets".
- Não diga "acima da diagonal quer dizer que sobrecobre". Diga "o que decide a cobertura é a inclinação entre os dois níveis, não a posição".
- Não diga que a regra é "a inclinação, não um ponto isolado" (é a legenda atual do filme, e a dissertação contrapõe inclinação a posição).
- Nota: a legenda da figura de confiabilidade na dissertação corrigida já traz a ressalva de cpu_activity (o controle cobre 0,72, fora da faixa de mais ou menos 5 pontos); ao citar a figura, diga o 0,72 junto.
- Não cite Platt (1999) nem Zadrozny e Elkan (2002) como referência própria: foram conferidos só pela lista de Guo et al. (2017). Cite Guo et al. (2017).

## 3. Regressão distribucional e quantílica

### O que é

Isto é contexto da literatura, não resultado meu (Koenker e Bassett, 1978; Meinshausen, 2006; Duan et al., 2020; Gneiting e Raftery, 2007). O problema: dois modelos com o mesmo erro médio podem dizer coisas muito diferentes sobre a incerteza. A regressão quantílica prevê um quantil em vez da média, usando a perda pinball, uma rampa assimétrica. Num exemplo inventado, no quantil 0,9 e com valor real 100, prever 90 custa 0,9 vezes 10, que dá 9, e prever 110 custa 0,1 vezes 10, que dá 1. A afirmação precisa: o valor que minimiza essa perda em média é exatamente o quantil; e uma distribuição se julga com uma regra de pontuação própria, em que ninguém ganha nota reportando outra coisa.

### Como encosta no meu trabalho

O controle aprende 19 quantis, de 0,05 a 0,95, por perda pinball nos rótulos reais; o aluno aprende as 19 curvas do professor por erro quadrático. Os dois braços diferem no alvo e na perda, e o efeito da diferença de perda não foi isolado. Quantis ajustados separadamente cruzam numa mediana de 96% das linhas do hold-out; reordenar os 19 valores elimina o cruzamento e melhora ou empata o CRPS em 20 de 20 nos dois braços. O juiz é o CRPS, estimado como duas vezes a pinball média na grade; por depender da grade, serve para comparações internas e não entre trabalhos. *Âncora: cap. 2, seção 2.4; cap. 6, seções 6.1 e 6.6.*

Contra os dois clássicos sem professor (experimento E1), o aluno vence em CRPS o melhor entre QRF e NGBoost em configuração padrão em 17 de 20 datasets (teste de sinal unilateral, p = 0,0013). Contra um oráculo que escolhe, dataset a dataset, a melhor de quatro alternativas sem professor, vence em 12 de 20 (p = 0,25). Perde para o QRF em 3 de 20 (wine_quality, california de alvo binarizado, physiochemical_protein). O QRF serve a 4,1 a 21,4 microssegundos por linha e o NGBoost a 12,2 a 31,9, a mesma faixa do aluno. *Âncora: cap. 6, seção 6.7.*

O que não medi: QRF e NGBoost ajustados (rodaram só na configuração padrão); outras famílias de aluno distribucional além do XGBoost e do MLP de quantis.

### Se perguntarem

- **(A100)** O que é a perda pinball, e por que ela ensina um quantil? **R:** É uma rampa assimétrica: no quantil tau, errar para baixo custa tau por unidade, e errar para cima custa um menos tau. No quantil 0,9 o modelo aprende que ficar abaixo é nove vezes pior que ficar acima, e se posiciona onde 90% dos valores reais ficam abaixo dele. O resultado clássico, de Koenker e Bassett, é que o minimizador da perda esperada é exatamente o quantil. No meu controle ela aparece com os 19 níveis da grade. *Âncora: cap. 2, seção 2.4; contexto: Koenker e Bassett (1978).*
- **(A100)** Qual a diferença entre o QRF e o NGBoost? **R:** Isto é contexto da literatura. O QRF, de Meinshausen, é uma floresta aleatória que guarda em cada folha todos os alvos de treino que caíram ali, e lê os quantis dessa amostra: não supõe forma nenhuma. O NGBoost, de Duan e colegas, faz boosting dos parâmetros de uma distribuição escolhida de antemão, por exemplo média e desvio de uma gaussiana, por gradiente natural sobre uma regra de pontuação. Na tese, os dois são os concorrentes do aluno que não precisam de professor. *Âncora: cap. 2, seção 2.4; cap. 6, seção 6.7; contexto: Meinshausen (2006); Duan et al. (2020).*
- **(A100)** O que é uma regra de pontuação própria, e por que a cobertura não é uma? **R:** Isto é contexto da literatura. Uma regra é própria quando a melhor nota esperada vem de reportar a distribuição em que se acredita; não dá para ganhar pontos inflando ou encolhendo a incerteza. Log-loss, pinball e CRPS são próprias. A cobertura sozinha não é: um intervalo absurdamente largo sempre cobre. Por isso eu leio cobertura junto com nitidez, que é a largura do intervalo. *Âncora: cap. 2, seções 2.1 e 2.4; contexto: Gneiting e Raftery (2007).*
- **(N49)** O CRPS já não mede calibração? Como o aluno pode ter CRPS melhor e cobertura pior? **R:** O CRPS premia calibração e nitidez juntas, numa nota só, sobre todos os níveis; a cobertura olha só a frequência entre os quantis 0,10 e 0,90. Dá para ganhar no total e perder nesse recorte. Pela minha conta sobre o artefato, no california de alvo binarizado o aluno tem CRPS 0,109 contra 0,180 do controle e cobre só 59% contra 88%: intervalos com cerca de um terço da largura, bem posicionados, mas estreitos demais. Por isso a cobertura foi registrada como cláusula separada da H2. *Âncora: cap. 2, seção 2.4; cap. 6, seção 6.2; médias de 10 sementes recalculadas de `results/distillation/distill.csv`.*
- **(A100)** Por que QRF e NGBoost rodaram sem ajuste de hiperparâmetros? **R:** Porque o E1 perguntava se o aluno vence clássicos fortes que não precisam de professor, e a configuração padrão é o que um praticante usaria primeiro. É um limite: com ajuste, eles poderiam encostar mais. Por isso o meu número forte vem com o par: 17 de 20 contra o melhor dos dois padrões, e só 12 de 20 contra o oráculo das quatro alternativas, que não é significativo. E por isso a regra de decisão manda testar um modelo distribucional nativo forte antes de destilar. *Âncora: cap. 6, seções 6.7 e 6.9.*

### Cuidado

- Não diga "o aluno vence os clássicos". Diga "vence o melhor de QRF e NGBoost em configuração padrão em 17 de 20; contra o oráculo de quatro alternativas, 12 de 20, p = 0,25".
- Não compare valores de CRPS com os de outros artigos: o estimador depende da grade.
- Não atribua a perda pinball ao livro de Koenker de 2005; a referência da dissertação é o artigo de Koenker e Bassett, de 1978.
- Não cite Gneiting, Balabdaoui e Raftery (2007) nem Gneiting e Ranjan (2011) de viva voz: estão na bibliografia, mas o banco não os conferiu.

## 4. Destilação e compressão

### O que é

Isto é contexto da literatura, não resultado meu (Buciluă, Caruana e Niculescu-Mizil, 2006; Hinton, Vinyals e Dean, 2015). O problema: o melhor modelo costuma ser caro demais para servir. Destilar é treinar um modelo barato, o aluno, para imitar as saídas de um caro, o professor. A ideia nasce como compressão de modelos e ganha a forma moderna com Hinton e colegas. Num exemplo inventado, para a foto de um cão o professor diz cão 0,90, lobo 0,09, carro 0,01; o rótulo diria só "cão". A afirmação precisa: as probabilidades que o professor dá às classes erradas carregam informação que o rótulo verdadeiro não tem. Quantizar e podar são outra família: mexem no próprio modelo, sem trocá-lo.

### Como encosta no meu trabalho

Em regressão, o rótulo suave é a curva de 19 quantis do professor no lugar do único valor observado. Destilar só a média não funcionou: a H1 é refutada, e o aluno pontual vence o controle em 4 de 20. Destilar a distribuição funcionou em parte: 16 de 20 datasets, com retenção mediana de 12 a 19% da vantagem do professor e a cobertura do aluno fora da faixa em 10 de 20. Um limite declarado: nenhum braço destila de um professor sem pré-treino, então o ganho não separa o que o prior do professor sabe do efeito de regredir em alvos suavizados. A rotulagem fora da dobra, herdada do Pocket FM, impede que os alvos suaves colapsem. *Âncora: cap. 2, seção 2.3; cap. 6, seções 6.3, 6.4 e 6.10.*

A fronteira de serviço compara três formas de baratear o professor nos mesmos hold-outs: destilar, reduzir o contexto e encolher o ensemble. A quantização da atenção não foi medida e fica como quarto braço no trabalho futuro. Poda a dissertação não discute. *Âncora: cap. 2, seção 2.7; cap. 6, seção 6.5; cap. 7, seção 7.5.*

### Se perguntarem

- **(A101)** De onde vem a destilação, e por que o rótulo suave ensina mais que o verdadeiro? **R:** Isto é contexto da literatura. Nasce como compressão de modelos com Buciluă, Caruana e Niculescu-Mizil, em 2006, que treinam um modelo compacto para imitar um ensemble, e ganha a forma moderna com Hinton, Vinyals e Dean, em 2015. O rótulo verdadeiro diz só qual é a classe certa; a saída do professor diz também o quanto cada classe errada era plausível, e isso é informação de semelhança dada exemplo a exemplo. Na minha regressão, o análogo é trocar um único valor observado, que é uma realização ruidosa, pela curva de quantis inteira do professor naquela linha. *Âncora: cap. 2, seção 2.3; contexto: Buciluă et al. (2006); Hinton et al. (2015).*
- **(N47)** A destilação da tese usa temperatura, como em Hinton? **R:** Não. A temperatura de Hinton amolece probabilidades de classe num softmax, e aqui a tarefa é regressão. O alvo do aluno são 19 valores na unidade do alvo, os quantis que o professor prevê para aquela linha, aprendidos por erro quadrático. O que sobra da ideia original é o princípio: a saída inteira do professor é um alvo mais rico que o valor observado. E no braço distribucional não misturo rótulo verdadeiro com rótulo do professor: o aluno vê só as curvas do professor, e o controle só os rótulos reais. *Âncora: cap. 2, seções 2.3 e 2.4; cap. 6, seção 6.1; `scripts/distill.py`.*
- **(A101)** Qual a diferença entre destilar, quantizar e podar? **R:** Isto é contexto da literatura. Destilar troca o modelo por outro, até de outra família, treinado nas saídas do primeiro; por isso pode mudar a ordem de grandeza do custo, e no meu caso o aluno deixa de carregar o contexto. Quantizar mantém o modelo e reduz a precisão numérica, por exemplo de 16 para 8 bits; podar mantém o modelo e remove partes pouco úteis; nos dois o ganho costuma ser um fator pequeno. As três se combinam: nada impede quantizar o professor e ainda destilar. *Âncora: cap. 2, seções 2.3 e 2.7.*
- **(A101)** Por que a quantização não entrou na fronteira de serviço? **R:** Não entrou; é o quarto braço que deixei como trabalho futuro. O exemplo que a dissertação cita é o de Kübler e colegas, de setembro de 2026: quantização para FP8 das consultas, chaves e valores da atenção, com aceleração de até 1,7 vez sobre núcleos de 16 bits, sem perda relevante de acurácia segundo os autores. Esse número é do artigo, não meu, e foi medido no TabPFN-v3 e no TabICLv2, não no TabPFN-2.5 que uso como professor; aplicá-la aqui seria experimento novo. *Âncora: cap. 2, seção 2.7; cap. 7, seção 7.5; contexto: Kübler et al. (2026).*
- **(A101)** E poda? **R:** A dissertação não discute poda. O vizinho mais próximo que ela cita é um trabalho que substitui até 96% dos blocos do transformer por um tradutor afim de forma fechada. Se a banca quiser, digo que é uma alavanca que não medi e que se combinaria com as outras. *Âncora: cap. 2, seção 2.7.*
- **(A101)** O ganho do aluno vem do que o professor sabe ou só de treinar em alvos mais suaves? **R:** A dissertação não separa as duas coisas, e diz isso. Como nenhum braço destila de um professor sem pré-treino, o ganho de 16 de 20 não distingue o que o prior do professor sabe do efeito de regredir em alvos suavizados. Separar exigiria um professor de controle sem pré-treino. *Âncora: cap. 6, seção 6.10.*

### Cuidado

- Não diga "primeira destilação de foundation model tabular". Diga "a destilação de foundation models tabulares é do Pocket FM, em classificação; o meu caso é a regressão distribucional".
- Não diga "o aluno herda o conhecimento do professor". Diga "parte da vantagem distribucional, 12 a 19% na mediana, em 16 de 20, com a cobertura fora da faixa em 10 de 20".
- Não apresente o 1,7 vez como número da dissertação: é do artigo de Kübler et al. (2026).
- Não cite o 7,4× como se estivesse na dissertação: ele só aparece no relatório estendido. O 880 do year_prediction está no cap. 6, sempre ao lado do 27×.

## 5. Seleção de algoritmos e meta-aprendizado

### O que é

Isto é contexto da literatura, não resultado meu (Rice, 1976). O problema: se nenhum modelo vence sempre, seria útil prever, antes de treinar, qual vence num dataset novo. A ideia é usar meta-características, propriedades do dataset medidas antes do treino, como número de linhas, de colunas, desbalanceamento e fração de colunas categóricas. Aprender essa escolha com muitos datasets é meta-aprendizado: cada dataset vira uma linha de treino, e o rótulo é quem venceu. Num exemplo inventado, se os datasets pequenos fossem sempre do foundation model e os grandes do GBDT, uma regra pelo número de linhas bastaria. A afirmação precisa: Rice formulou o problema de seleção de algoritmos como prever o melhor algoritmo a partir de características do problema.

### Como encosta no meu trabalho

Eu testei a sugestão do jeito honesto, com validação leave-one-dataset-out, LODO: uma árvore de profundidade 2 treinada em 17 datasets prevê a família vencedora do décimo oitavo, repetindo para os 18. No estudo de 11 modelos, ela acerta 0,11 contra 0,44 do chute da classe majoritária; no de 14 modelos, 0,72 contra 0,78. Trocar a classe do roteador não muda: árvore de profundidade 3, vizinhos mais próximos e regressão logística também não vencem a maioria, 0 de 8 células. A conclusão é "não aprendível sob LODO, com estas classes de roteador, neste N", não impossibilidade geral. Por isso o arcabouço decide por restrições verificáveis, latência, número de classes e exigência de explicação, e não contém preditor de família vencedora; a árvore fica só como ilustração descritiva. *Âncora: cap. 2, seção 2.6; cap. 5, seção 5.2.*

### Se perguntarem

- **(A102)** Por que, com 18 datasets, não dá para aprender a escolher? **R:** Porque cada dataset é uma única linha de treino, e cada rodada de LODO treina com 17. Num exemplo inventado, com 17 linhas, quatro meta-características e três famílias, uma árvore de quatro folhas fica com uns quatro datasets por folha, e basta um dataset atípico para trocar a resposta de uma folha inteira. Além disso, com 14 modelos a família dos foundation models vence quase sempre, a maioria já acerta 0,78, e sobra pouco para o roteador aprender. A causa mais provável é o tamanho da amostra, e é assim que a dissertação a formula. *Âncora: cap. 5, seção 5.2.*
- **(A102)** Então meta-aprendizado não funciona? **R:** Não é isso que eu digo. A conclusão vale sob LODO, com estas classes de roteador e com N igual a 18. McElfresh e colegas, numa grade maior, acharam que meta-características predizem em parte quando as redes vencem. E Herre e colegas, em 2026, apontam na mesma direção que eu para a era dos foundation models: abordagens globais por meta-características não se mostram robustas para escolher entre esses modelos. *Âncora: cap. 2, seção 2.7; cap. 5, seção 5.2.*
- **(A102)** O que é uma meta-característica, no seu caso? **R:** É uma propriedade do dataset medida antes de treinar: tamanho, dimensionalidade, desbalanceamento e fração de atributos categóricos. O roteador é um classificador pequeno que recebe essas propriedades e tenta prever a família vencedora. Cada dataset é uma linha de treino, e a família vencedora é o rótulo. *Âncora: cap. 2, seção 2.6; cap. 5, seção 5.2.*
- **(A102)** As políticas fixas, como "sempre foundation model", foram validadas fora da amostra? **R:** Não. A árvore é o único componente do arcabouço avaliado sob LODO. O regret das políticas fixas é descritivo, medido nos mesmos datasets. *Âncora: cap. 5, seções 5.1, 5.2 e 5.3.*

### Cuidado

- Não diga "roteador que recomenda" nem "roteador validado". Diga "o roteador aprendido não vence a classe majoritária sob LODO; ficou só como ilustração descritiva".
- Não diga "é impossível aprender a escolher". Diga "não aprendível sob LODO, com estas classes, neste N".
- Não detalhe os "quatro espaços" de Rice como citação do artigo original: o banco os conferiu só em fonte secundária. Use a formulação da dissertação.
- Não cite o teorema "não há almoço grátis" (Wolpert, 1996): referência não conferida.

## 6. Comparação estatística de classificadores

### O que é

Isto é contexto da literatura, não resultado meu (Demšar, 2006; Benavoli, Corani, Demšar e Zaffalon, 2017). O problema: comparar vários modelos em vários datasets sem se enganar. Num exemplo inventado, uma AUC de 0,95 num dataset fácil não se compara com 0,75 num difícil; por isso trabalho com posições, os ranks. Demšar recomenda Wilcoxon para dois modelos e Friedman com pós-testes para vários. O limite é que esse arcabouço só rejeita igualdade, nunca a estabelece. A afirmação precisa de Benavoli e colegas: fixa-se uma região de equivalência prática, a ROPE, e estima-se a probabilidade posterior de a diferença cair dentro dela, à esquerda ou à direita.

### Como encosta no meu trabalho

A unidade de análise é o dataset, nunca a dobra: N igual a 10 na binária, 3 na multiclasse e 5 na regressão. No núcleo binário, de 11 modelos, Friedman rejeita a igualdade dos ranks (qui-quadrado de 31,3, p de 5,2 vezes dez elevado a menos quatro), mas com k igual a 11 e N igual a 10 a diferença crítica de Nemenyi é 4,77, e a barra do topo liga o líder ao grupo. A equivalência vem da camada bayesiana, com ROPE de mais ou menos 0,01 de AUC, uma convenção declarada, com sensibilidade em 0,005 e 0,02. Pelo critério leniente, 8 dos 10 não líderes equivalem ao TabPFN; pelo estrito, que é a convenção de Benavoli, só 3 de 10, os três GBDTs. O raio e os cortes foram fixados depois do início da análise, e o prior põe uma pseudo-observação de peso 0,6 dentro da ROPE, o que puxa resultados de N pequeno para a equivalência. Multiclasse e regressão são descritivas: com N igual a 5, o menor p bilateral do Wilcoxon é 0,0625. *Âncora: cap. 2, seção 2.5; cap. 3, seção 3.7; cap. 4, seção 4.1.*

### Se perguntarem

- **(A103)** Por que ranks, Friedman e Nemenyi, e não médias com teste t? **R:** Isto é contexto da literatura, de Demšar. As métricas não são comensuráveis entre datasets, e as suposições do teste t e da ANOVA, normalidade e variâncias iguais, raramente valem nesse cenário. Friedman pergunta se há alguma diferença entre os ranks médios; Nemenyi diz quais pares se separam pela diferença crítica. No meu caso a diferença crítica é larga, 4,77, que é a consequência esperada de muitos modelos e poucos datasets. *Âncora: cap. 2, seção 2.5; cap. 4, seção 4.1; contexto: Demšar (2006).*
- **(A103)** Por que acrescentar a análise bayesiana com ROPE? **R:** Porque não rejeitar não é evidência de equivalência. Benavoli e colegas defendem trocar o teste de hipótese nula pela análise bayesiana, que pode afirmar "praticamente equivalente" com uma probabilidade. Eu uso os dois: o frequentista para dizer se há diferença, o bayesiano para dizer se ela é irrelevante. Com a ressalva de que o raio de 0,01 e os cortes foram fixados depois do início da análise. *Âncora: cap. 2, seção 2.5; cap. 3, seção 3.7; contexto: Benavoli et al. (2017).*
- **(A103)** Por que dois critérios, 8 de 10 e 3 de 10? Qual vale? **R:** São dois resumos da mesma posterior que não dão o mesmo número. O leniente pergunta se a massa esperada na ROPE passa de 0,5; o estrito, que é a convenção de Benavoli, pergunta se a ROPE é a maior das três regiões em pelo menos 95% das amostras. Pelo estrito, só XGBoost, LightGBM e CatBoost se qualificam. Eu reporto os dois, e a formulação segura é a do estrito. *Âncora: cap. 2, seção 2.5; cap. 4, seção 4.1.*
- **(A103)** Por que a unidade é o dataset e não a dobra? **R:** Porque dobras do mesmo dataset compartilham exemplos e não são independentes. Tratá-las como réplicas infla o N, o que se chama pseudo-replicação. Por isso os meus testes operam sobre 10, 3 e 5 datasets, e multiclasse e regressão ficam descritivas. *Âncora: cap. 3, seção 3.7.*

### Cuidado

- Não diga "sob a mesma barra, os modelos são iguais". Diga "não distinguíveis com este N".
- Não diga que a ROPE foi pré-registrada. Diga "convenção declarada, fixada depois do início da análise, com sensibilidade ao raio".
- Não diga "8 de 10 são equivalentes" sem dizer o critério. Pelo estrito, são 3 de 10.
- A frase de que a camada bayesiana "raramente aparece em benchmarks tabulares" é da dissertação, apoiada nas buscas do projeto; não a reforce como fato conferido à parte.
