# Rendered by scripts/rollout/start_canary.sh with envsubst: ${STABLE_WEIGHT}, ${CANARY_WEIGHT}.
apiVersion: gateway.networking.k8s.io/v1
kind: HTTPRoute
metadata:
  name: ticket-classifier
  namespace: serving
spec:
  parentRefs:
    - name: ticket-gateway
  rules:
    - matches:
        - path: {type: PathPrefix, value: /}
      backendRefs:
        - name: ticket-classifier-predictor
          port: 80
          weight: ${STABLE_WEIGHT}
        - name: ticket-classifier-canary-predictor
          port: 80
          weight: ${CANARY_WEIGHT}
