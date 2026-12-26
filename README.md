# Fineline Atelier — Conversor de Risco de Bordado (SVG/PDF)

Uma ferramenta web com estética **neumórfica romântica** para transformar ilustrações minimalistas e fotos de referência em riscos de bordado limpos, vetorizados em **SVG** e prontos para imprimir em **PDF** (com guia circular de bastidor e paleta sugerida de linhas DMC).

## Funcionalidades
- **Limpeza e extração de contornos** com OpenCV (`Traço Canny` e `Linha Suave` via Adaptive Threshold)
- **Vetorização em SVG** pronta para softwares de corte/edição ou redimensionamento infinito
- **Exportação de folha PDF em A4** com círculo guia no tamanho exato do bastidor (10 cm a 24 cm)
- **Sugestão automática de paleta** via K-Means mapeada para tons de linha de bordado (inspirada na cartela DMC)
- **Interface neumórfica romântica** com prévia direta dentro do bastidor

## Como rodar na sua máquina
1. Extraia o arquivo `avoiig-fineline-atelier.zip`.
2. Abra o terminal na pasta e instale as dependências:
   ```bash
   py -m pip install -r requirements.txt
   ```
3. Inicie o servidor:
   ```bash
   py app.py
   ```
4. Acesse `http://127.0.0.1:5000` no navegador.

---
*Crafted by **avoiig***
