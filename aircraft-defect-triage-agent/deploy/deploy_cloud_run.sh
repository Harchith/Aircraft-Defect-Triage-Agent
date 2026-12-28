#!/usr/bin/env bash
# Deploy Aircraft Defect Triage Agent to Google Cloud Run (Free Tier friendly).
# REMINDER: Set a GCP Billing Budget Alert (e.g., $1-$5) in Google Cloud Console before deploying.
set -euo pipefail

PROJECT_ID="${GCP_PROJECT_ID:?Set GCP_PROJECT_ID first}"
REGION="${GCP_REGION:-asia-south1}"
SERVICE_NAME="aircraft-defect-triage-agent"
GROQ_API_KEY="${GROQ_API_KEY:?Set GROQ_API_KEY first}"

gcloud config set project "${PROJECT_ID}"
gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com

gcloud run deploy "${SERVICE_NAME}" \
  --source . \
  --region "${REGION}" \
  --platform managed \
  --allow-unauthenticated \
  --memory 2Gi \
  --cpu 1 \
  --min-instances 0 \
  --max-instances 2 \
  --set-env-vars "LLM_PROVIDER=groq,LLM_MODEL=openai/gpt-oss-20b,GROQ_API_KEY=${GROQ_API_KEY}"
