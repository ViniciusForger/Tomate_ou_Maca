import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"

import streamlit as st
import cv2
import numpy as np
import tensorflow as tf
from PIL import Image
from tensorflow.keras.layers import DepthwiseConv2D as OriginalDepthwiseCov2D

# Compatibilidade com modelo do Teachable Machine
class CustomDepthwiseConv2D(OriginalDepthwiseCov2D):
    def __init__(self, *args, **kwargs):
        kwargs.pop('groups', None)
        super().__init__(*args, **kwargs)

# O Streamlit recarrega o código todo a cada clique. 
# Esse @st.cache_resource garante que o modelo só seja carregado uma única vez!
@st.cache_resource
def carregar_modelo_e_classes():
    # Carrega modelo
    modelo = tf.keras.models.load_model(
        'keras_model.h5',
        compile=False,
        custom_objects={'DepthwiseConv2D': CustomDepthwiseConv2D}
    )
    # Carrega classes
    with open('labels.txt', 'r', encoding='utf-8') as arquivo:
        classes = [linha.strip() for linha in arquivo.readlines()]
        
    return modelo, classes

# ----- INTERFACE DO STREAMLIT -----

st.set_page_config(page_title="Classificador de Frutas", page_icon="OI", layout="wide")

st.title("Maçã ou Tomate?")
st.write("Faça o upload de uma ou mais fotos para a Inteligência Artificial analisar.")

# Chama a função que carrega o modelo
model, class_names = carregar_modelo_e_classes()

# Cria uma "memória" para o campo de upload (caso não exista)
if "chave_upload" not in st.session_state:
    st.session_state["chave_upload"] = 0

# Componente de Upload (conectado à nossa chave dinâmica)
arquivos_imagens = st.file_uploader(
    "Selecione várias fotos da pasta", 
    type=["jpg", "jpeg", "png"], 
    accept_multiple_files=True,
    key=str(st.session_state["chave_upload"])
)

# Verifica se o usuário enviou pelo menos uma imagem
if arquivos_imagens:
    # Botão de limpar logo abaixo do upload!
    if st.button("Limpar Imagens", type="primary"):
        st.session_state["chave_upload"] += 1
        st.rerun() # Atualiza a página na mesma hora para limpar a tela
    # Verifica se o usuário enviou pelo menos uma imagem    
    st.write(f"Você enviou {len(arquivos_imagens)} imagem(ns) para análise. 👇")
    
    # Daqui para baixo continua igual ao que você já tem...
    # for arquivo in arquivos_imagens:
    #     st.divider()

    
    # Faz um loop por todas as imagens que foram enviadas
    for arquivo in arquivos_imagens:
        st.divider() # Cria uma linha separadora entre as frutas
        
        # Cria duas colunas: a da esquerda (col1) para a foto, a da direita (col2) para o resultado
        col1, col2 = st.columns(2)
        
        # Lógica da Coluna 1: Mostrar a Imagem
        with col1:
            imagem_pil = Image.open(arquivo)
            st.image(imagem_pil, caption=arquivo.name, use_container_width=True)
            
        # Lógica da Coluna 2: Inteligência Artificial
        with col2:
            # Preparar a imagem
            imagem_array = np.array(imagem_pil)
            
            # Se a imagem for PNG (tiver canal de transparência RGBA), converte para RGB
            if imagem_array.shape[-1] == 4:
                imagem_array = cv2.cvtColor(imagem_array, cv2.COLOR_RGBA2RGB)
                
            # Redimensiona e normaliza
            imagem_redimensionada = cv2.resize(imagem_array, (224, 224))
            imagem_normalizada = np.asarray(imagem_redimensionada, dtype=np.float32)
            imagem_normalizada = (imagem_normalizada / 127.5) - 1
            entrada = np.expand_dims(imagem_normalizada, axis=0)
            
            # Fazer a Previsão
            previsao = model.predict(entrada, verbose=0)
            indice = np.argmax(previsao[0])
            confianca = previsao[0][indice]
            classe = class_names[indice]
            
            # Remove os números da classe
            nome_limpo = classe.split(" ", 1)[-1] if " " in classe else classe
            
            # Mostrar o resultado
            st.subheader("Veredito:")
            
            # O filtro de confiança
            if confianca < 0.75:
                st.warning(f"IA confusa (Confiança: {confianca * 100:.1f}%)")
                st.write("A imagem pode estar ruim, ou a fruta é muito parecida com a outra.")
            else:
                if "maça" in nome_limpo.lower() or "maca" in nome_limpo.lower():
                    st.success("É uma **Maçã**!")
                else:
                    st.error("É um **Tomate**!")
                    
            st.metric(label="Confiança", value=f"{confianca * 100:.1f}%")