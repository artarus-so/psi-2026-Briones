FROM python:3.12-slim AS base
ENV MPLBACKEND=Agg
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install .

FROM base AS dev
RUN pip install ".[dev]"
COPY tests ./tests
CMD ["pytest", "-q"]

FROM base AS runtime
ENTRYPOINT ["psi-lab2"]
