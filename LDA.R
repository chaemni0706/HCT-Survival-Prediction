# 필요한 라이브러리 로드
library(MASS)
library(ggplot2)
library(caret)

# 데이터 로드 (train.csv 파일 경로 확인 필요)
data <- read.csv("train.csv")

# 데이터 확인
str(data)

# NA 값 제거 (필요 시 적용)
data <- na.omit(data)

# efs를 factor로 변환 (LDA는 범주형 종속 변수가 필요)
data$efs <- as.factor(data$efs)

# 데이터 분할 (학습용 80%, 테스트용 20%)
set.seed(123)  # 재현성을 위해 시드 설정
train_indices <- sample(1:nrow(data), size = 0.8 * nrow(data))
train_data <- data[train_indices, ]
test_data <- data[-train_indices, ]

# LDA 모델 생성
lda_model <- lda(efs ~ ., data = train_data)

# LDA 모델 요약 출력
print(lda_model)

# 테스트 데이터에 대해 예측
lda_pred <- predict(lda_model, test_data)

# 예측 결과와 실제 값을 비교하여 혼동 행렬 생성
conf_matrix <- table(Predicted = lda_pred$class, Actual = test_data$efs)
print(conf_matrix)

# 정확도 계산
accuracy <- sum(diag(conf_matrix)) / sum(conf_matrix)
cat("Accuracy:", accuracy, "\n")

# Confusion Matrix 데이터를 막대그래프로 시각화 (숫자 포함)
conf_matrix_df <- as.data.frame(as.table(conf_matrix))
ggplot(conf_matrix_df, aes(x = Actual, y = Freq, fill = Predicted)) +
  geom_bar(stat = "identity", position = "dodge") +
  geom_text(aes(label = Freq), vjust = -0.5, position = position_dodge(0.9)) +
  labs(title = "Confusion Matrix Bar Chart with Counts",
       x = "Actual Class",
       y = "Frequency") +
  theme_minimal()

# 클래스별 정확도 계산
class_accuracy <- diag(conf_matrix) / rowSums(conf_matrix)
class_accuracy_df <- data.frame(Class = names(class_accuracy), Accuracy = class_accuracy)

# 클래스별 정확도 막대그래프 (숫자 포함)
ggplot(class_accuracy_df, aes(x = Class, y = Accuracy, fill = Class)) +
  geom_bar(stat = "identity") +
  geom_text(aes(label = round(Accuracy, 2)), vjust = -0.5) +
  labs(title = "Class-wise Accuracy with Values",
       x = "Class",
       y = "Accuracy") +
  theme_minimal()
