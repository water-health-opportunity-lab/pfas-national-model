local({
  project <- Sys.getenv("RENV_PROJECT", unset = getwd())
  Sys.setenv(RENV_PATHS_CACHE = file.path(project, "renv/cache"))
  source(file.path(project, "renv/activate.R"))
})
