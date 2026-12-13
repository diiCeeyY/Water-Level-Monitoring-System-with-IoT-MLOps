FROM nodered/node-red:5.0.10-24

USER root
RUN cd /usr/src/node-red && npm install --omit=dev node-red-contrib-postgresql@0.16.2 js-yaml@4.1.1
COPY --chown=node-red:node-red flows.json /data/flows.json
COPY --chown=node-red:node-red credentials.template.json /data/flows_cred.json
USER node-red
