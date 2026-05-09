# =========================================================================
# PROYECTO 3 - Regresión Lineal con TF-IDF
# =========================================================================
library(caret)
library(ggplot2)
library(gridExtra)

cat("\014")
if(!is.null(dev.list())) dev.off()
rm(list=ls())

tryCatch({
  setwd(dirname(rstudioapi::getActiveDocumentContext()$path))
}, error = function(e) message("Warning: guarda el script primero."))

source("linear-regression-utils.R")

# --- CARGA ---
data <- read.csv("../data/2026_meneame-news.csv", stringsAsFactors = FALSE)

# --- LIMPIEZA ---
# Quitamos columnas no numéricas
data$Texto    <- NULL
data$Etiqueta <- NULL

cat("Dimensiones:", nrow(data), "noticias x", ncol(data), "columnas\n")

# Correlación con Comentarios
cat("\n=== CORRELACIONES CON COMENTARIOS ===\n")
print.data.correlations(data[, !colnames(data) %in% c("Clicks")], "Comentarios")

# Correlación con Clicks
cat("\n=== CORRELACIONES CON CLICKS ===\n")
print.data.correlations(data[, !colnames(data) %in% c("Comentarios")], "Clicks")

# =========================================================================
# FUNCIÓN: Genera N modelos y devuelve el mejor
# =========================================================================
train.best.model <- function(data, target, n_models = 10, training_p = 0.8) {
  
  # Separamos features de objetivo
  # Quitamos la otra variable objetivo para no "hacer trampa"
  other_target <- ifelse(target == "Comentarios", "Clicks", "Comentarios")
  model_data <- data[, !colnames(data) %in% c(other_target)]
  
  best_model  <- NULL
  best_mae    <- Inf
  all_maes    <- numeric(n_models)
  
  cat("\n=== Entrenando 10 modelos para:", target, "===\n")
  
  for (i in 1:n_models) {
    # Partición aleatoria distinta cada iteración
    idx      <- createDataPartition(y = model_data[[target]], p = training_p, list = FALSE)
    train_d  <- model_data[idx, ]
    test_d   <- model_data[-idx, ]
    
    # Entrenar modelo
    formula  <- as.formula(paste(target, "~ ."))
    model    <- lm(formula, data = train_d)
    
    # Evaluar
    pred     <- predict(model, test_d)
    mae      <- mean(abs(pred - test_d[[target]]))
    all_maes[i] <- mae
    
    cat(paste0("  Modelo ", i, " - MAE: ", round(mae, 2), "\n"))
    
    # Guardar si es el mejor
    if (mae < best_mae) {
      best_mae   <- mae
      best_model <- model
      best_test  <- test_d
      best_pred  <- pred
    }
  }
  
  cat(paste0("\n  >> Mejor MAE: ", round(best_mae, 2), 
             " (modelo ", which.min(all_maes), ")\n"))
  
  return(list(
    model      = best_model,
    mae        = best_mae,
    all_maes   = all_maes,
    test_data  = best_test,
    prediction = best_pred
  ))
}


# Entrenar los 10 modelos para cada objetivo
result_comentarios <- train.best.model(data, "Comentarios")
result_clicks      <- train.best.model(data, "Clicks")

# Ver resumen del mejor modelo
cat("\n--- MEJOR MODELO: Comentarios ---\n")
print(paste0("MAE: ", round(result_comentarios$mae, 4)))
print.model.summary(result_comentarios$model)
plot.model.residuals(result_comentarios$test_data$Comentarios,
                     result_comentarios$prediction, "Comentarios")

cat("\n--- MEJOR MODELO: Clicks ---\n")
print(paste0("MAE: ", round(result_clicks$mae, 4)))
print.model.summary(result_clicks$model)
plot.model.residuals(result_clicks$test_data$Clicks,
                     result_clicks$prediction, "Clicks")


