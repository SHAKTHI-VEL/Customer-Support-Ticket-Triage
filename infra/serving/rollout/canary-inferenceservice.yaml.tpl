# Rendered by scripts/rollout/start_canary.sh with envsubst: ${MODEL_URI}, ${IMAGE}.
# Same container as the stable service; the ONLY difference is MODEL_URI (and 1 replica).
apiVersion: serving.kserve.io/v1beta1
kind: InferenceService
metadata:
  name: ticket-classifier-canary
  namespace: serving
  labels:
    rollout-role: canary
  annotations:
    serving.kserve.io/deploymentMode: Standard
spec:
  predictor:
    minReplicas: 1
    maxReplicas: 1
    containers:
      - name: kserve-container
        image: ${IMAGE}
        imagePullPolicy: IfNotPresent
        ports:
          - containerPort: 8080
            protocol: TCP
        env:
          - name: MLFLOW_TRACKING_URI
            value: http://mlflow-mlflow.mlflow.svc.cluster.local:5000
          - name: MODEL_URI
            value: ${MODEL_URI}
          - name: CONFIDENCE_THRESHOLD
            value: "0.5"
          - name: LOG_LEVEL
            value: INFO
        resources:
          requests: {cpu: 250m, memory: 384Mi}
          limits: {cpu: "1", memory: 768Mi}
        startupProbe:
          httpGet: {path: /health, port: 8080}
          periodSeconds: 5
          failureThreshold: 36
        livenessProbe:
          httpGet: {path: /health, port: 8080}
          periodSeconds: 20
          timeoutSeconds: 3
          failureThreshold: 3
        readinessProbe:
          httpGet: {path: /ready, port: 8080}
          periodSeconds: 10
          timeoutSeconds: 3
          failureThreshold: 3
        securityContext:
          runAsNonRoot: true
          runAsUser: 1000
          allowPrivilegeEscalation: false
          readOnlyRootFilesystem: true
          capabilities: {drop: [ALL]}
        volumeMounts:
          - name: tmp
            mountPath: /tmp
    volumes:
      - name: tmp
        emptyDir:
          sizeLimit: 512Mi
