# Gemma REST API

A REST API built with FastAPI that provides access to the Gemma language model through simple HTTP endpoints. The project is containerized using Docker and deployed on Railway.

## Project Goal

The main goal of this project is to create a simple and secure REST API that allows applications or users to send prompts to the Gemma model and receive AI-generated responses.

## Technologies Used

- Python
- FastAPI
- Gemma LLM
- Pydantic
- Uvicorn
- Docker
- Git & GitHub
- Railway
- Postman

## Architecture

```text
Client / Postman
       |
       v
Railway Public URL
       |
       v
FastAPI REST API
       |
       v
API Key Authentication
       |
       v
Gemma LLM
       |
       v
Generated Response
