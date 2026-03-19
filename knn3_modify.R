# 필요한 패키지 설치
if (!requireNamespace("class", quietly = TRUE)) install.packages("class")
if (!requireNamespace("ggplot2", quietly = TRUE)) install.packages("ggplot2")

# 패키지 로드
library(class)
library(ggplot2)

# 데이터 로드
train_data <- read.csv("train.csv")

# 타겟값 설정
target <- "efs"

# 타겟 변수와 피처 분리
y <- train_data[[target]]
x <- train_data[setdiff(names(train_data), target)]

# 데이터 나누기 (학습: 80%, 테스트: 20%)
set.seed(123)
train_idx <- sample(seq_len(nrow(train_data)), size = 0.8 * nrow(train_data))

x_train <- x[train_idx, ]
y_train <- y[train_idx]

x_test <- x[-train_idx, ]
y_test <- y[-train_idx]

# 하이퍼파라미터 튜닝: 다양한 k 값 평가
tune_results <- data.frame(k = integer(), Accuracy = numeric())

for (k in seq(1, 15, by = 2)) {
  y_pred <- knn(train = x_train, test = x_test, cl = y_train, k = k)
  accuracy <- mean(y_pred == y_test)
  tune_results <- rbind(tune_results, data.frame(k = k, Accuracy = accuracy))
}

# 가장 높은 정확도를 가진 k 선택
best_k <- tune_results$k[which.max(tune_results$Accuracy)]
cat("Best k:", best_k, "with Accuracy:", max(tune_results$Accuracy), "\n")

# 최적 k로 모델 재학습 및 평가
y_pred_best <- knn(train = x_train, test = x_test, cl = y_train, k = best_k)
final_accuracy <- mean(y_pred_best == y_test)

# 결과 출력
cat("Final k-NN Accuracy (k=", best_k, "):", final_accuracy, "\n")

# 정확도 막대그래프 시각화
accuracy_df <- data.frame(Model = paste("k-NN (k=", best_k, ")", sep = ""), Accuracy = final_accuracy)

# 하이퍼파라미터 튜닝 결과 시각화
ggplot(tune_results, aes(x = factor(k), y = Accuracy)) +
  geom_bar(stat = "identity", fill = "lightgreen") +
  geom_text(aes(label = sprintf("%.2f", Accuracy)), vjust = -0.5, size = 3) +
  labs(title = "k-NN Hyperparameter Tuning Results", x = "k", y = "Accuracy") +
  theme_minimal()

# 최적 k의 정확도 시각화
ggplot(accuracy_df, aes(x = Model, y = Accuracy)) +
  geom_bar(stat = "identity", fill = "skyblue") +
  geom_text(aes(label = sprintf("%.2f", Accuracy)), vjust = -0.5, size = 5) +
  ylim(0, 1) +
  labs(title = "Final k-NN Model Accuracy", x = "Model", y = "Accuracy") +
  theme_minimal()
