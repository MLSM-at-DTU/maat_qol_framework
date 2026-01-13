# Build documentation

1. Make sure you are in the right directory
```shell
cd docs
```

1. Rebuild static HTML
```shell
make html
```

2. If you need to remove current documentation
```shell
make clean
```

3. To add a new user `bob` with access via user+password
```shell
htpasswd .htpasswd bob
```


# Using Docker+Nginx

1. Rebuild static HTML
```shell
make html
```

2. Rebuild Docker image
```shell
docker build -t sphinx-docs .
```

3. Restart container
```shell
docker stop <container_id>
docker rm <container_id>
docker run -d -p 8080:80 sphinx-docs
```

# Using Docker-compose

1. Rebuild static HTML
```shell
make html
```

2. Start the container
```shell
docker-compose up -d
```