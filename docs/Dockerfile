# Dockerfile
FROM nginx:alpine

# Remove default config
RUN rm /etc/nginx/conf.d/default.conf

# Copy your custom config
COPY nginx.conf /etc/nginx/conf.d/default.conf

# Copy the built Sphinx HTML to Nginx directory
COPY build/html/ /usr/share/nginx/html

# Add basic auth credentials
COPY .htpasswd /etc/nginx/.htpasswd