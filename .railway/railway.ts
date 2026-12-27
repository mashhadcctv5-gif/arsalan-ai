import { defineRailway, project, service } from "railway/iac";

export default defineRailway(() => {
  const api = service("arslan-plus-api", {
    root: "arslan-plus/server",
    start: "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8080}",
    healthcheck: "/health",
  });
  return project("arsalan-ai", { resources: [api] });
});
