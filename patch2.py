with open('agents/trust_agent.py') as f:
    content = f.read()
content = content.replace(
    '"regression":     0.85,',
    '"regression":     0.85,\n        "log_regression": 0.87,'
)
with open('agents/trust_agent.py', 'w') as f:
    f.write(content)
print('Done')
