# PowerShell deployment script for Google Cloud Run.
# REMINDER: Set a GCP Billing Budget Alert in Google Cloud Console before deploying.
param(
    [Parameter(Mandatory=$true)][string]$ProjectId,
    [Parameter(Mandatory=$true)][string]$GroqApiKey,
    [string]$Region = "asia-south1",
    [string]$ServiceName = "aircraft-defect-triage-agent"
)

$ErrorActionPreference = "Stop"

gcloud config set project $ProjectId
gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com

gcloud run deploy $ServiceName `
  --source . `
  --region $Region `
  --platform managed `
  --allow-unauthenticated `
  --memory 2Gi `
  --cpu 1 `
  --min-instances 0 `
  --max-instances 2 `
  --set-env-vars "LLM_PROVIDER=groq,LLM_MODEL=openai/gpt-oss-20b,GROQ_API_KEY=$GroqApiKey"
