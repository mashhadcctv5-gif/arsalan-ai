import { defineRailway, project, service } from "railway/iac";

export default defineRailway(() => {
  const api = service("arslan-plus-api", {
    root: "arslan-plus/server",
    healthcheck: "/health",
  });
  return project("arsalan-ai", { resources: [api] });
});
