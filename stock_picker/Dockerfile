# Dockerfile para projeto de agentes
FROM python:3.11-slim

# Instalar dependências do sistema
RUN apt-get update && apt-get install -y \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Configurar diretório de trabalho
WORKDIR /workspace

# Copiar requirements se existir
COPY requirements.txt* ./

# Instalar dependências Python
RUN pip install --no-cache-dir \
    crewai \
    crewai_tools \
    python-dotenv \
    ollama

# Configurar usuário não-root
RUN useradd -m -s /bin/bash developer
USER developer

# Comando padrão
CMD ["/bin/bash"]
