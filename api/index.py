"""Vercel serverless entrypoint for the PPE Monitoring Flask dashboard."""

from src.web.app import create_app

app = create_app()
