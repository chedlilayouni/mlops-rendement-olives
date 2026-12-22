// TP6 - Pipeline Jenkins équivalent au workflow GitHub Actions.
// Déclenché par le webhook GitHub (Payload URL : https://<adresse-publique>/github-webhook/).
// Identifiant Jenkins requis : "ghcr-credentials" (utilisateur GitHub + jeton write:packages).
// Plugins : Pipeline, Git, GitHub, Docker Pipeline, JUnit, Credentials Binding, Timestamper.
pipeline {
    agent any

    triggers {
        githubPush()
    }

    options {
        timestamps()
        disableConcurrentBuilds()
        buildDiscarder(logRotator(numToKeepStr: '10'))
    }

    environment {
        GHCR_OWNER = 'chedlilayouni'
        IMAGE      = "ghcr.io/${GHCR_OWNER}/rendement-olives-api"
    }

    stages {
        stage('Checkout') {
            steps {
                checkout scm
                script {
                    env.TAG = "sha-${sh(script: 'git rev-parse --short=7 HEAD', returnStdout: true).trim()}"
                    env.BRANCHE = env.BRANCH_NAME ?: (env.GIT_BRANCH ?: '').replaceAll('^origin/', '')
                }
                echo "Branche : ${env.BRANCHE}, tag : ${env.TAG}"
            }
        }

        // Les étapes Python tournent dans le même conteneur que la CI GitHub (python:3.11)
        stage('Installation') {
            agent { docker { image 'python:3.11-slim'; args '-u root'; reuseNode true } }
            steps {
                sh '''
                    python -m venv venv
                    . venv/bin/activate
                    pip install --upgrade pip
                    pip install -r requirements-dev.txt
                '''
            }
        }

        stage('Entraînement') {
            agent { docker { image 'python:3.11-slim'; args '-u root'; reuseNode true } }
            steps {
                sh '. venv/bin/activate && python ci/entrainer_ci.py --seuil-r2 0.80'
            }
        }

        stage('Tests') {
            agent { docker { image 'python:3.11-slim'; args '-u root'; reuseNode true } }
            steps {
                sh '. venv/bin/activate && pytest -v --junitxml=rapport-tests.xml'
            }
            post {
                always {
                    junit 'rapport-tests.xml'
                }
            }
        }

        stage('Image Docker') {
            steps {
                sh 'docker build -f docker/Dockerfile -t $IMAGE:$TAG .'
            }
        }

        stage('Test du conteneur') {
            steps {
                sh '''
                    docker rm -f olives-jenkins-test || true
                    docker run -d --name olives-jenkins-test $IMAGE:$TAG
                    for i in $(seq 1 20); do
                        docker exec olives-jenkins-test python -c "import urllib.request; print(urllib.request.urlopen('http://localhost:8000/health').read().decode())" && break
                        sleep 2
                    done
                '''
            }
            post {
                always {
                    sh 'docker rm -f olives-jenkins-test || true'
                }
            }
        }

        stage('Publication GHCR') {
            when {
                expression { env.BRANCHE == 'develop' }
            }
            steps {
                withCredentials([usernamePassword(credentialsId: 'ghcr-credentials',
                                                  usernameVariable: 'GHCR_USER',
                                                  passwordVariable: 'GHCR_TOKEN')]) {
                    sh '''
                        echo "$GHCR_TOKEN" | docker login ghcr.io -u "$GHCR_USER" --password-stdin
                        docker tag $IMAGE:$TAG $IMAGE:latest
                        docker push $IMAGE:$TAG
                        docker push $IMAGE:latest
                    '''
                }
            }
        }
    }

    post {
        always {
            sh 'docker logout ghcr.io || true'
            deleteDir()
        }
    }
}
