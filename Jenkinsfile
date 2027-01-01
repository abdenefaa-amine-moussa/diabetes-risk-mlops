// Agent Linux avec python3-venv et docker. Identifiant Jenkins "ghcr" : utilisateur GitHub + token write:packages
pipeline {
    agent any
    triggers { githubPush() }
    stages {
        stage('Installation') {
            steps { sh 'python3 -m venv venv && venv/bin/pip install -r requirements-dev.txt' }
        }
        stage('Entraînement') { steps { sh 'venv/bin/python ci/entrainer_ci.py' } }
        stage('Tests') { steps { sh 'venv/bin/pytest -q' } }
        stage('Image') { steps { sh 'docker build -f docker/Dockerfile -t diabetes-api:$BUILD_NUMBER .' } }
        stage('Publication GHCR') {
            when { expression { env.GIT_BRANCH == 'origin/develop' || env.BRANCH_NAME == 'develop' } }
            steps {
                withCredentials([usernamePassword(credentialsId: 'ghcr', usernameVariable: 'GH_USER', passwordVariable: 'GH_TOKEN')]) {
                    sh '''
                      IMAGE=ghcr.io/$(echo "$GH_USER" | tr 'A-Z' 'a-z')/diabetes-api-jenkins
                      echo "$GH_TOKEN" | docker login ghcr.io -u "$GH_USER" --password-stdin
                      docker tag diabetes-api:$BUILD_NUMBER $IMAGE:$BUILD_NUMBER
                      docker push $IMAGE:$BUILD_NUMBER
                      docker logout ghcr.io
                    '''
                }
            }
        }
    }
}
